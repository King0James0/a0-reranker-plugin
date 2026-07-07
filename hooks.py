"""Framework runtime hooks (run in /opt/venv-a0), called by the plugin installer/uninstaller."""


def install():
    """Called once after the plugin is placed -- wrap memory search without a restart."""
    from usr.plugins.a0_reranker.helpers import setup

    setup.ensure()


def uninstall():
    """Called before the plugin dir is deleted -- unwrap memory search (no trace left)."""
    from usr.plugins.a0_reranker.helpers import setup

    setup.cleanup()
