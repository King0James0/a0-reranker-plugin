"""a0_reranker public `rerank()` API check — the callable contract external plugins (Vivy) defer to.

Pure / stdlib: monkeypatches reranker._score so it needs no live endpoint. Proves the public
rerank(query, documents) returns [(orig_index, score), ...] best-first or None, degrades on every
failure path, and never raises. (The instruction-tuned scoring itself — qwen3_score template +
auto-probe — is exercised against a real endpoint by the live install, not here.)

Run:  python tests/rerank_api_check.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "helpers"))

import reranker  # noqa: E402

CFG = {"rerank_endpoint": "http://example:8002", "rerank_api": "auto"}


def main() -> int:
    failures = []

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
        if not cond:
            failures.append(name)

    orig_score = reranker._score
    try:
        # best-first ordering: doc 1 (score .9) outranks doc 0 (.2) outranks doc 2 (.05)
        reranker._score = lambda q, texts, cfg: [0.2, 0.9, 0.05]
        out = reranker.rerank("q", ["a", "b", "c"], config=CFG)
        check("returns_pairs_best_first", out == [(1, 0.9), (0, 0.2), (2, 0.05)], str(out))
        check("indices_are_original_positions", [i for i, _ in out] == [1, 0, 2])

        # None scores are dropped, the rest still rank
        reranker._score = lambda q, texts, cfg: [None, 0.5, None]
        out2 = reranker.rerank("q", ["a", "b", "c"], config=CFG)
        check("none_scores_filtered", out2 == [(1, 0.5)], str(out2))

        # all-None scores → None (nothing rankable)
        reranker._score = lambda q, texts, cfg: [None, None]
        check("all_none_returns_none", reranker.rerank("q", ["a", "b"], config=CFG) is None)

        # _score raising → None (never propagates)
        def boom(q, texts, cfg):
            raise RuntimeError("endpoint down")
        reranker._score = boom
        check("score_error_degrades", reranker.rerank("q", ["a"], config=CFG) is None)

        # degradation: empty docs / no endpoint / no config → None (and _score never called)
        reranker._score = lambda q, texts, cfg: (_ for _ in ()).throw(AssertionError("must not call _score"))
        check("empty_docs_none", reranker.rerank("q", [], config=CFG) is None)
        check("no_endpoint_none", reranker.rerank("q", ["a"], config={"rerank_api": "auto"}) is None)
        check("blank_endpoint_none", reranker.rerank("q", ["a"], config={"rerank_endpoint": "  "}) is None)
        # config=None with no A0 framework present → _plugin_config() returns {} → None
        check("no_framework_config_none", reranker.rerank("q", ["a"]) is None)
    finally:
        reranker._score = orig_score

    print("SUMMARY " + ("ALL PASS" if not failures else f"FAILURES: {failures}"), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
