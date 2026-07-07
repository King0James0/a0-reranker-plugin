---
name: reranker-status
description: Check the a0_reranker plugin — test whether the configured reranker endpoint is reachable and scoring correctly (it probes both the standard /rerank API and the vLLM Qwen3 /score API and reports which one works), and show the current reranker config (enabled, shadow vs live, API mode, endpoint, candidate pool). Use when the user asks "is the reranker working", "test the reranker", "check reranker status", "is reranking on", "which reranker API", or "configure the reranker".
---

# Reranker status check

Run ONE python block via `code_execution_tool` (runtime=python) that reads the plugin config,
probes the endpoint with a known relevant/irrelevant pair, and reports which API ranks correctly.

1. Run this script:
   ```python
   import json, urllib.request
   from helpers import plugins
   cfg = plugins.get_plugin_config("a0_reranker") or {}
   ep = (cfg.get("rerank_endpoint") or "").strip().rstrip("/")
   model = cfg.get("rerank_model") or "a0-reranker"
   api = (cfg.get("rerank_api") or "auto").strip().lower()
   to = float(cfg.get("rerank_timeout", 30))
   print("enabled =", cfg.get("rerank_enabled", True), "| apply(live) =", cfg.get("rerank_apply", True),
         "| api =", api, "| candidates =", cfg.get("rerank_candidates", 20))
   print("endpoint =", ep or "(not set)", "| model =", model)
   q = "What is the capital of Japan?"
   docs = ["Tokyo is the capital of Japan.", "Bananas are yellow."]

   def post(path, payload):
       req = urllib.request.Request(ep + path, data=json.dumps(payload).encode(),
                                    headers={"Content-Type": "application/json"})
       with urllib.request.urlopen(req, timeout=to) as r:
           return json.load(r)

   def try_rerank():  # standard Cohere/Jina/Infinity/TEI/vLLM
       for path in ("/v1/rerank", "/rerank"):
           try:
               r = post(path, {"query": q, "documents": docs, "texts": docs, "model": model})
               items = r.get("results") or r.get("data") or (r if isinstance(r, list) else [])
               s = {}
               for it in items:
                   s[it.get("index")] = it.get("relevance_score", it.get("score"))
               if 0 in s and 1 in s:
                   return path, s
           except Exception:
               continue
       return None, None

   def try_qwen3():  # vLLM Qwen3-Reranker /score with client-side judge template
       T = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the '
            'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
            '<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant '
            'passages that answer the query\n<Query>: {q}\n<Document>: {d}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')
       try:
           r = post("/score", {"model": model, "text_1": [T.format(q=q, d=d) for d in docs], "text_2": ["", ""]})
           return {d["index"]: d["score"] for d in r.get("data", [])}
       except Exception:
           return None

   if not ep:
       print("RESULT: inert — set the reranker endpoint in Settings -> Agent -> Reranker.")
   else:
       order = []
       if api in ("auto", "rerank"): order.append("rerank")
       if api in ("auto", "qwen3_score"): order.append("qwen3_score")
       chosen = None
       for mode in order:
           if mode == "rerank":
               path, s = try_rerank()
           else:
               s, path = try_qwen3(), "/score"
           if s and s.get(0) is not None and s.get(1) is not None:
               correct = s.get(0) > s.get(1)
               print(f"[{mode}{(' '+path) if path else ''}] Tokyo={round(s[0],4)} bananas={round(s[1],4)} -> {'correct' if correct else 'WRONG order'}")
               if correct and not chosen:
                   chosen = mode
       if chosen:
           print(f"RESULT: HEALTHY — reranks correctly via the '{chosen}' API.")
       elif order:
           print("RESULT: REACHABLE but no API ranked correctly — check the model id / API mode.")
       else:
           print("RESULT: UNREACHABLE — endpoint not answering.")
   ```
2. Report to the user: enabled / live-or-shadow / api mode / candidates / endpoint, which API ranked
   correctly (and the probe scores), and — if unset or failing — the exact fix.

Rules:
- Read-only. Do not change config; if the user wants to change it, direct them to
  **Settings → Agent → Reranker**.

Failure handling:
- `RESULT: inert` → set **Reranker endpoint** in Settings → Agent → Reranker.
- `RESULT: UNREACHABLE` → endpoint URL wrong or server down; verify the base URL (no trailing API
  path) and that the reranker is serving.
- `RESULT: REACHABLE but no API ranked correctly` → wrong model id, or force the right **Reranker
  API** (standard `rerank` vs vLLM `qwen3_score`) instead of `auto`.
