"""a0_reranker client -- supports two reranker server APIs, with auto-detection.

Two ways reranker servers expose scoring:

  - "rerank"        : the standard cross-encoder rerank API (Cohere / Jina / Infinity /
                      Text-Embeddings-Inference / vLLM's own /v1/rerank). POST query + a list
                      of documents, get back results with a relevance score per document. The
                      server applies whatever prompt/template the model needs.

  - "qwen3_score"   : a vLLM-served *Qwen3-Reranker* via the /score endpoint. Qwen3-Reranker
                      scores relevance by answering a yes/no judge prompt (P(yes) over the
                      [no, yes] tokens), but vLLM's /score and /v1/rerank do NOT apply that
                      judge template -- so we must render it CLIENT-SIDE and POST it to /score,
                      or the scores are meaningless. This mode handles that.

`rerank_api: auto` (default) probes the endpoint with a known relevant/irrelevant pair and picks
whichever API actually ranks the relevant document above the irrelevant one -- which correctly
distinguishes a real /rerank server from a vLLM-Qwen3 endpoint whose /rerank is broken without the
template. The detected (mode, path) is cached per endpoint.

Stdlib only. The blocking HTTP runs in a thread executor so it never blocks the async event loop.
"""

from __future__ import annotations

import asyncio
import json
import urllib.request

PLUGIN_NAME = "a0_reranker"  # must match plugin.yaml `name` and the plugin folder name

_DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

# Qwen3-Reranker judge template. The trailing assistant<think></think> puts the model at the
# yes/no decision token so the scoring head reads P(yes).
_TEMPLATE = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n<Instruct>: {instr}\n<Query>: {query}\n<Document>: {doc}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

# Canonical correctness probe for auto-detect: the relevant doc must outrank the irrelevant one.
_PROBE_QUERY = "What is the capital of Japan?"
_PROBE_DOCS = ["Tokyo is the capital of Japan.", "Bananas are yellow."]

# endpoint -> (mode, path). Cached so we probe an endpoint at most once per process.
_MODE_CACHE: dict = {}

# endpoint -> monotonic expiry. A FAILED probe is cached too (short TTL) so a down or
# black-holed endpoint doesn't get re-probed (up to 3 x timeout of stall) on EVERY
# memory recall — without it, one wedged endpoint costs ~90s per recall until restart.
_NEG_CACHE: dict = {}
_NEG_TTL_S = 300.0


def _neg_cached(endpoint) -> bool:
    import time
    exp = _NEG_CACHE.get(endpoint)
    if exp is None:
        return False
    if time.monotonic() < exp:
        return True
    _NEG_CACHE.pop(endpoint, None)
    return False


def _neg_remember(endpoint) -> None:
    import time
    _NEG_CACHE[endpoint] = time.monotonic() + _NEG_TTL_S


def _post(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _call_qwen3_score(endpoint, model, instr, max_doc, timeout, query, texts):
    """vLLM Qwen3-Reranker via /score with the judge template rendered client-side."""
    rendered = [_TEMPLATE.format(instr=instr, query=str(query), doc=str(t)[:max_doc]) for t in texts]
    payload = {"text_1": rendered, "text_2": [""] * len(rendered)}
    if model:
        payload["model"] = model
    resp = _post(endpoint + "/score", payload, timeout)
    scores = [None] * len(texts)
    for item in resp.get("data", []) or []:
        idx = item.get("index", 0)
        if isinstance(idx, int) and 0 <= idx < len(scores):
            scores[idx] = item.get("score")
    return scores


def _parse_rerank(resp, n):
    """Parse a standard rerank response (Cohere/Jina/vLLM: {results:[{index,relevance_score}]};
    TEI: a bare list of {index,score}). Returns scores in input order."""
    items = resp.get("results") if isinstance(resp, dict) else resp
    if items is None and isinstance(resp, dict):
        items = resp.get("data")
    scores = [None] * n
    for it in items or []:
        idx = it.get("index")
        sc = it.get("relevance_score", it.get("score"))
        if isinstance(idx, int) and 0 <= idx < n:
            scores[idx] = sc
    return scores


def _call_rerank(endpoint, path, model, max_doc, timeout, query, texts):
    """Standard cross-encoder rerank API. `documents` is the common field; TEI uses `texts`."""
    docs = [str(t)[:max_doc] for t in texts]
    payload = {"query": str(query), "documents": docs, "texts": docs, "top_n": len(docs)}
    if model:
        payload["model"] = model
    resp = _post(endpoint + path, payload, timeout)
    return _parse_rerank(resp, len(texts))


def _ranks_correctly(scores):
    """The relevant probe doc (index 0) must outrank the irrelevant one (index 1). Scale-
    independent, so it works for normalized (0..1) and raw-logit rerankers alike."""
    try:
        return scores[0] is not None and scores[1] is not None and scores[0] > scores[1]
    except Exception:
        return False


def _resolve(endpoint, api, model, instr, max_doc, timeout):
    """Return (mode, path) to use for this endpoint. Honors an explicit `api`; otherwise probes."""
    if api == "qwen3_score":
        return ("qwen3_score", "/score")
    if api == "rerank":
        # find a working rerank path once
        if endpoint in _MODE_CACHE and _MODE_CACHE[endpoint][0] == "rerank":
            return _MODE_CACHE[endpoint]
        if not _neg_cached(endpoint):
            for path in ("/v1/rerank", "/rerank"):
                try:
                    _call_rerank(endpoint, path, model, max_doc, timeout, _PROBE_QUERY, _PROBE_DOCS)
                    _MODE_CACHE[endpoint] = ("rerank", path)
                    return _MODE_CACHE[endpoint]
                except Exception:
                    continue
            _neg_remember(endpoint)
        return ("rerank", "/v1/rerank")  # let the real call surface the error
    # auto: pick whatever ranks the probe correctly
    if endpoint in _MODE_CACHE:
        return _MODE_CACHE[endpoint]
    if _neg_cached(endpoint):
        return None  # recently probed and failed -> fail-safe without re-stalling
    for path in ("/v1/rerank", "/rerank"):
        try:
            sc = _call_rerank(endpoint, path, model, max_doc, timeout, _PROBE_QUERY, _PROBE_DOCS)
            if _ranks_correctly(sc):
                _MODE_CACHE[endpoint] = ("rerank", path)
                return _MODE_CACHE[endpoint]
        except Exception:
            continue
    try:
        sc = _call_qwen3_score(endpoint, model, instr, max_doc, timeout, _PROBE_QUERY, _PROBE_DOCS)
        if _ranks_correctly(sc):
            _MODE_CACHE[endpoint] = ("qwen3_score", "/score")
            return _MODE_CACHE[endpoint]
    except Exception:
        pass
    _neg_remember(endpoint)
    return None  # nothing detected -> caller fail-safes (re-probed after the TTL)


def _score(query, texts, cfg):
    """Return a relevance score per text, in input order. Raises on error (caller fail-safes)."""
    endpoint = (cfg.get("rerank_endpoint") or "").strip().rstrip("/")
    model = (cfg.get("rerank_model") or "").strip()
    instr = cfg.get("rerank_instruction") or _DEFAULT_INSTRUCTION
    api = (cfg.get("rerank_api") or "auto").strip().lower()
    try:
        max_doc = int(cfg.get("rerank_max_doc_chars", 8000))
    except Exception:
        max_doc = 8000
    try:
        timeout = float(cfg.get("rerank_timeout", 30))
    except Exception:
        timeout = 30.0
    resolved = _resolve(endpoint, api, model, instr, max_doc, timeout)
    if not resolved:
        raise RuntimeError("no working reranker API detected at endpoint")
    mode, path = resolved
    if mode == "rerank":
        return _call_rerank(endpoint, path, model, max_doc, timeout, query, texts)
    return _call_qwen3_score(endpoint, model, instr, max_doc, timeout, query, texts)


def _plugin_config():
    """Best-effort read of this plugin's resolved config from the A0 framework. Guarded so this
    module stays importable standalone (the pure scoring functions never need the framework) — the
    framework import fires only when a caller of the public `rerank()` omits an explicit config."""
    try:
        from helpers import plugins

        return plugins.get_plugin_config(PLUGIN_NAME) or {}
    except Exception:
        return {}


def rerank(query, documents, *, config=None):
    """PUBLIC callable API — the authoritative entry point another plugin defers to.

    Score `documents` (a list of plain strings) against `query` and return
    ``[(orig_index, score), ...]`` sorted best-first (orig_index = position in the input list), or
    ``None`` on any failure / no endpoint configured / no scores. This is the SAME instruction-tuned
    scoring the memory-recall wrap uses (the `qwen3_score` judge template + the `auto` correctness
    probe, §`_score`/`_resolve`) — so a consumer plugin with its own candidate set can
    ``from usr.plugins.a0_reranker.helpers import reranker; reranker.rerank(q, docs)`` instead of
    re-implementing the broken-`/v1/rerank` workaround.

    SYNC + blocking HTTP — call it from a thread when in an async context (the async memory-recall
    path uses `rerank_docs`, which runs `_score` in an executor). `config` defaults to this plugin's
    resolved config. Degradation-aware: a `None` return means 'reranker unavailable', and the caller
    keeps its prior order (never raises into the caller)."""
    if not documents:
        return None
    cfg = config if config is not None else _plugin_config()
    if not cfg or not (cfg.get("rerank_endpoint") or "").strip():
        return None
    try:
        scores = _score(query, list(documents), cfg)
    except Exception:
        return None
    pairs = [(i, float(s)) for i, s in enumerate(scores) if isinstance(s, (int, float))]
    if not pairs:
        return None
    pairs.sort(key=lambda p: p[1], reverse=True)
    return pairs


async def rerank_docs(query, docs, cfg):
    """Reorder LangChain Documents by reranker relevance to `query`, highest first. Async-safe
    (the HTTP call runs in an executor). Raises on reranker error -- the wrapper that calls this
    falls back to the original recall order."""
    texts = [getattr(d, "page_content", "") or "" for d in docs]
    loop = asyncio.get_event_loop()
    scores = await loop.run_in_executor(None, lambda: _score(query, texts, cfg))
    paired = list(zip(docs, scores))
    paired.sort(key=lambda p: (p[1] if isinstance(p[1], (int, float)) else float("-inf")), reverse=True)
    return [d for d, _ in paired]
