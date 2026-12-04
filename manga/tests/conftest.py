import pytest

from manga import settings


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: a heavy end-to-end test, skipped unless asked for with -m slow')


def pytest_collection_modifyitems(config, items):
    """Slow tests run only when a -m expression is given (-m slow for those alone, -m 'slow or not slow' for all)."""
    if config.option.markexpr:
        return
    skip = pytest.mark.skip(reason='slow: run with -m slow')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def shipped_settings():
    """Every test runs on the shipped defaults, whatever settings.local.toml or MANGA_SETTINGS hold. (Loaded before
    each test only: whatever a test changes is replaced before the next one.)"""
    settings.load(argv=False, user=False)
