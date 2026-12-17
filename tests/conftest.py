import pytest

from webagent import server


@pytest.fixture(autouse=True)
def fresh_provider_cooldown():
    """Provider pauses are process-wide. Keep each test independent."""
    server._cooldown.clear()
    yield
    server._cooldown.clear()
