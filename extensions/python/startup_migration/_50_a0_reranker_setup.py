from helpers.extension import Extension
from usr.plugins.a0_reranker.helpers import setup


class A0RerankerSetup(Extension):
    """Runs at framework startup. Re-wraps memory search on every boot (idempotent)."""

    def execute(self, **kwargs):
        setup.ensure()
