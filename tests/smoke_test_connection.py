"""a0_reranker Test-connection smoke (v1.0.2) — the two Test-button contracts:

1. An explicit Test click is ALWAYS a live probe: a stale negative-cached verdict for the endpoint
   (one earlier failed probe poisons `_NEG_CACHE` for the TTL) must NOT make Test fail after the
   user fixes the config. Test evicts the endpoint's cache entries before probing.
2. A green Test on UNSAVED form values appends the "Settings not saved yet" hint, and drops it when
   the saved config matches.

Pure fakes — no live endpoint, no A0. Run: python tests/smoke_test_connection.py
"""

import asyncio
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


SAVED_CFG = {"rerank_endpoint": ""}


def _install_fakes():
    api_mod = types.ModuleType("helpers.api")
    api_mod.ApiHandler = type("ApiHandler", (), {})
    api_mod.Request = type("Request", (), {})
    ps_mod = types.ModuleType("helpers.print_style")
    ps_mod.PrintStyle = type("PS", (), {"__init__": lambda self, **k: None,
                                        "print": lambda self, *a, **k: None})
    helpers_pkg = types.ModuleType("helpers"); helpers_pkg.__path__ = []
    for name, mod in {"helpers": helpers_pkg, "helpers.api": api_mod,
                      "helpers.print_style": ps_mod}.items():
        sys.modules[name] = mod

    for name in ("usr", "usr.plugins", "usr.plugins.a0_reranker", "usr.plugins.a0_reranker.helpers"):
        m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "usr.plugins.a0_reranker.helpers.reranker", os.path.join(REPO, "helpers", "reranker.py"))
    rr = importlib.util.module_from_spec(spec)
    sys.modules["usr.plugins.a0_reranker.helpers.reranker"] = rr
    spec.loader.exec_module(rr)
    sys.modules["usr.plugins.a0_reranker.helpers"].reranker = rr

    setup_mod = types.ModuleType("usr.plugins.a0_reranker.helpers.setup")
    setup_mod.config = lambda agent=None: dict(SAVED_CFG)
    sys.modules["usr.plugins.a0_reranker.helpers.setup"] = setup_mod
    sys.modules["usr.plugins.a0_reranker.helpers"].setup = setup_mod

    spec2 = importlib.util.spec_from_file_location(
        "a0rr_test_connection", os.path.join(REPO, "api", "test_connection.py"))
    tc = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(tc)
    return rr, tc


def main() -> int:
    rr, tc = _install_fakes()
    EP = "http://example:8002"
    cfg = {"rerank_endpoint": EP, "rerank_api": "auto", "rerank_model": "m"}

    # fake scoring: qwen3_score ranks the probe pair CORRECTLY (relevant 0.9 > irrelevant 0.1)
    rr._call_qwen3_score = lambda endpoint, model, instr, max_doc, timeout, query, texts: [0.9, 0.1]
    rr._call_rerank = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no rerank api"))

    handler = tc.TestConnection.__new__(tc.TestConnection)

    def run(config):
        return asyncio.run(handler.process({"config": config}, None))

    # 1. clean state → success
    r = run(cfg)
    check("clean_probe_succeeds", r.get("success") is True, str(r))

    # 2. POISONED negative cache → Test must still succeed (the eviction/bypass)
    import time
    rr._NEG_CACHE[EP] = time.monotonic() + 300
    rr._MODE_CACHE.pop(EP, None)
    r = run(cfg)
    check("test_bypasses_stale_negative_cache", r.get("success") is True, str(r))
    check("neg_cache_evicted_for_endpoint", EP not in rr._NEG_CACHE)
    check("good_verdict_repopulates_mode_cache", rr._MODE_CACHE.get(EP, ("", ""))[0] == "qwen3_score")

    # 3. unsaved-endpoint hint: saved config empty → hint present
    SAVED_CFG["rerank_endpoint"] = ""
    r = run(cfg)
    check("unsaved_hint_present", "not saved yet" in r.get("message", ""), r.get("message", ""))

    # 4. saved matches (trailing-slash tolerant) → hint absent
    SAVED_CFG["rerank_endpoint"] = EP + "/"
    r = run(cfg)
    check("saved_match_no_hint", "not saved yet" not in r.get("message", ""), r.get("message", ""))

    # 5. no endpoint in the form → friendly message, no probe
    r = run({"rerank_endpoint": ""})
    check("no_endpoint_friendly", r.get("success") is False and "enter one above" in r.get("message", ""))

    # 6. all probes fail → failure message (and the endpoint may re-cache negative for the hot path)
    rr._call_qwen3_score = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down"))
    r = run(cfg)
    check("down_endpoint_reports_failure", r.get("success") is False)

    print("SUMMARY " + ("ALL PASS" if not FAILS else f"FAILURES: {FAILS}"), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
