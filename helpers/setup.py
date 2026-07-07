"""a0_reranker setup (framework runtime, /opt/venv-a0).

Wraps Memory.search_similarity_threshold so the documents recalled from memory are reranked
by a cross-encoder before they enter the prompt. Best-effort everywhere -- never raise (a
setup failure must not block A0 startup), and the wrap itself is fail-safe (any reranker
error falls back to the original recall order).
"""

from __future__ import annotations

PLUGIN_NAME = "a0_reranker"  # must match plugin.yaml `name` and the plugin folder name


def _log(msg: str) -> None:
    try:
        from helpers.print_style import PrintStyle

        PrintStyle(font_color="cyan").print(f"[{PLUGIN_NAME}] {msg}")
    except Exception:
        print(f"[{PLUGIN_NAME}] {msg}")


def config(agent=None) -> dict:
    """Resolved plugin config (default_config.yaml + scope overrides). Best-effort."""
    try:
        from helpers import plugins

        return plugins.get_plugin_config(PLUGIN_NAME, agent) or {}
    except Exception:
        return {}


def ensure() -> None:
    """Idempotent: wrap the memory similarity search so recalled docs get reranked. Runs on
    every boot (startup_migration) and on install (hooks.install). Never raise."""
    try:
        from plugins._memory.helpers.memory import Memory
    except Exception as e:
        _log(f"memory class not importable; reranker inactive ({e})")
        return
    try:
        current = Memory.search_similarity_threshold
        if getattr(current, "_a0_reranker_wrapped", False):
            return  # already wrapped -- idempotent
        original = current

        async def search_similarity_threshold(self, query, limit, threshold, filter=""):
            cfg = config(getattr(self, "agent", None))
            endpoint = (cfg.get("rerank_endpoint") or "").strip()
            if not cfg.get("rerank_enabled", True) or not endpoint:
                return await original(self, query, limit, threshold, filter)
            try:
                pool = max(int(cfg.get("rerank_candidates", 20)), int(limit))
            except Exception:
                pool = max(20, int(limit) if isinstance(limit, int) else 20)
            docs = await original(self, query, pool, threshold, filter)
            if not docs or len(docs) <= 1:
                return docs[:limit]
            try:
                from usr.plugins.a0_reranker.helpers import reranker as rr

                ordered = await rr.rerank_docs(query, list(docs), cfg)
            except Exception as e:
                _log(f"rerank call failed; using original recall order ({e})")
                return docs[:limit]
            if cfg.get("rerank_apply", True):
                return ordered[:limit]
            return docs[:limit]  # shadow: computed but not applied

        search_similarity_threshold._a0_reranker_wrapped = True
        search_similarity_threshold._a0_reranker_original = original
        Memory.search_similarity_threshold = search_similarity_threshold
        try:
            endpoint = str((config(None) or {}).get("rerank_endpoint", "") or "").strip()
        except Exception:
            endpoint = ""
        if endpoint:
            _log("active -- memory recall reranking is live")
        else:
            _log("loaded -- inert until a rerank endpoint is configured")
    except Exception as e:
        _log(f"ensure() failed ({e})")


def cleanup() -> None:
    """Unwrap the search method so uninstall leaves no trace. Never raise."""
    try:
        from plugins._memory.helpers.memory import Memory

        current = Memory.search_similarity_threshold
        if getattr(current, "_a0_reranker_wrapped", False):
            Memory.search_similarity_threshold = current._a0_reranker_original
            _log("unwrapped memory search")
    except Exception as e:
        _log(f"cleanup() failed ({e})")
