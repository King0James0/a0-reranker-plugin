"""Test the configured reranker endpoint from the settings UI.

Probes the endpoint with a known relevant/irrelevant pair and reports which API works. Uses the
config posted from the settings form (so you can test before saving). Framework runtime.
"""

import asyncio

from helpers.api import ApiHandler, Request

from usr.plugins.a0_reranker.helpers import reranker

_Q = "What is the capital of Japan?"
_DOCS = ["Tokyo is the capital of Japan.", "Bananas are yellow."]


class TestConnection(ApiHandler):
    async def process(self, input: dict, request: Request) -> dict:
        cfg = (input or {}).get("config", {}) or {}
        endpoint = (cfg.get("rerank_endpoint") or "").strip()
        if not endpoint:
            return {"success": False, "message": "No reranker endpoint set — enter one above first."}

        def probe():
            ep = endpoint.rstrip("/")
            # An explicit Test click is ALWAYS a live probe: evict any cached verdict for this
            # endpoint first. Without this, one failed probe (typo'd URL, server briefly down)
            # negative-caches the endpoint and every Test inside the TTL keeps failing even after
            # the user fixes the config — the user IS the retry policy here, never a cache.
            reranker._MODE_CACHE.pop(ep, None)
            getattr(reranker, "_NEG_CACHE", {}).pop(ep, None)
            scores = reranker._score(_Q, _DOCS, cfg)
            mode = reranker._MODE_CACHE.get(ep, ((cfg.get("rerank_api") or "auto"), ""))[0]
            return scores, mode

        try:
            loop = asyncio.get_event_loop()
            scores, mode = await loop.run_in_executor(None, probe)
        except Exception as e:
            return {"success": False, "message": f"Could not get a working reranker at this endpoint: {e}"}

        s = (list(scores) + [None, None])[:2]
        if s[0] is None or s[1] is None:
            return {"success": False, "message": "Responded but returned no scores — check the model id / API mode."}
        if s[0] > s[1]:
            # Test probes the FORM values — remind the user when those values aren't persisted
            # yet (a green Test with an unsaved endpoint leaves the plugin inert).
            unsaved = ""
            try:
                from usr.plugins.a0_reranker.helpers import setup as _setup

                saved = (_setup.config().get("rerank_endpoint") or "").strip()
                if saved.rstrip("/") != endpoint.rstrip("/"):
                    unsaved = " Settings not saved yet — click Save to activate."
            except Exception:
                pass
            return {
                "success": True,
                "message": (f"Connected — reranks correctly via the '{mode}' API "
                            f"(relevant {round(s[0], 3)} > irrelevant {round(s[1], 3)})."
                            + unsaved),
            }
        return {
            "success": False,
            "message": (f"Reachable, but the ranking looks wrong (relevant {round(s[0], 3)} vs "
                        f"irrelevant {round(s[1], 3)}). Try forcing the Reranker API mode or check the model id."),
        }
