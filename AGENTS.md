# AGENTS.md — operating contract for `a0_reranker`

You are working on an Agent Zero plugin. It monkeypatch-wraps the framework's memory recall
(`Memory.search_similarity_threshold`) on EVERY installed instance — a mistake here silently
scrambles or breaks the agent's memory on every recall, or wedges A0 startup. Follow these rules
exactly. They are not suggestions.

## What this plugin is
A standalone reranking layer for stock Agent Zero memory: it wraps the built-in memory similarity
search, pulls a larger candidate pool, scores it against the user's own cross-encoder reranker
endpoint (standard `rerank` API or a vLLM-served Qwen3-Reranker via client-templated `/score`),
and returns the best matches first. One config surface (Settings → Agent → Reranker), one public
callable (`helpers.reranker.rerank`) other plugins may consume. Zero pip dependencies (stdlib +
A0 surfaces only); publishable + uninstall-clean.

## HARD INVARIANTS — never violate
1. **The wrap is fail-safe — reranking can NEVER break memory.** Any reranker error, timeout, or
   misconfiguration falls back to the ORIGINAL recall order (`helpers/setup.py` wrap); `_score`
   raising is caught at the wrap, never propagated into `Memory`. Setup/boot failures must never
   block A0 startup (everything in `extensions/python/startup_migration/_50_a0_reranker_setup.py`
   is best-effort).
2. **The correctness probe is load-bearing — never replace it with a reachability check.** A
   vLLM-served Qwen3-Reranker ANSWERS `/v1/rerank` with garbage scores (the missing judge-template
   bug), so "does it respond?" is the trap. `auto` detection (`helpers/reranker.py _resolve`) must
   keep ranking a known relevant/irrelevant pair and picking the API that ranks it CORRECTLY.
3. **The judge template renders CLIENT-side in `qwen3_score` mode** (`_TEMPLATE` → `/score`).
   Removing/altering it breaks scoring on the primary self-hosted target.
4. **The negative-probe TTL cache (`_NEG_CACHE`, 300s) bounds the RECALL hot path only** — a
   black-holed endpoint must not stall every recall — and it must NEVER gate an explicit user
   action: the Test button (`api/test_connection.py`) evicts the endpoint's `_MODE_CACHE` +
   `_NEG_CACHE` entries and probes live, always.
5. **Test ≠ Save.** Test probes the POSTED form values without persisting; a green Test with
   unsaved values appends the "Settings not saved yet — click Save to activate" hint. Never make
   Test write config.
6. **The public `rerank(query, documents, *, config=None)` contract is frozen:** returns
   `[(orig_index, score), ...]` best-first or `None`; SYNC + blocking; NEVER raises into the
   caller. External plugins consume it — signature/semantics changes break them silently.
7. **Uninstall unwraps and leaves no trace.** The uninstall hook restores the original
   `search_similarity_threshold`; the plugin installs nothing on the system and stores no data.
8. **Bounded + fail-safe:** every HTTP call carries a timeout (`rerank_timeout`; probes are capped
   at seconds, not the full budget); the wrap runs blocking HTTP off the event loop (executor) —
   never add a path that calls `rerank`/`_score` on the loop.
9. **Secrets are read at call time by NAME from A0 Secrets** (`rerank_api_key_secret` → the
   secret's VALUE never lands in config/logs/shipped files).

## Build discipline
- **Framework-agnostic core, one A0 seam.** `helpers/reranker.py` is stdlib-only (urllib/json) and
  takes config as an arg; ONLY `helpers/setup.py` + `extensions/` + `api/` import Agent Zero.
- **Per change:** `py_compile` every `.py`; run `tests/smoke_test_connection.py` (pure fakes) —
  and against a live endpoint, `tests/rerank_api_check.py`. Bump `plugin.yaml` `version` for every
  shippable change.
- **Push == Release.** Cut a tagged Release (tag == `plugin.yaml` version) with the installable
  zip + user-facing notes on every push that ships.
- **Keep THIS file current** — update it in the SAME change whenever an invariant, cited path, or
  what-the-plugin-is changes. A stale contract misleads (worse than none).
- **Opsec (public repo):** no secrets, IPs, internal hostnames, personal email, or local paths in
  shipped files. Commits: single human author, GitHub no-reply email, NO AI/`Co-Authored-By`
  trailers.

## Knowledge map (one source of truth each — never duplicate)
- **Structure + user docs** (what it does, every config key, setup): `README.md`.
- **Process gotchas**: this file.
- **The wrap seam + A0 mechanics**: below.

## Verified A0 mechanics (confirm against the LIVE instance; versions move constantly)
- The wrap seam is `Memory.search_similarity_threshold` — verified working v1.19 through v2.2
  (live-checked 2026-07-06: the startup extension wrapped/unwrapped cleanly on an
  `agent0ai/agent-zero:v2.2` instance).
- `plugins.get_plugin_config(name)` returns the saved `config.json` **OR** defaults — **NEVER
  merged**. A fresh install has NO `config.json`; the default `rerank_endpoint` is `""` so the
  plugin is inert until the user saves an endpoint.
- Plugin API handlers (`api/*.py` extending `ApiHandler`) auto-register at
  `/plugins/a0_reranker/<name>`; they require the webui's auth/CSRF (a raw curl 405/403s — that is
  correct, not a bug).
- vLLM model-id gotcha: a payload with `"model": ""` (empty string) 404s; OMIT the field to let a
  single-model server serve its default.
