import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import pytest  # noqa: E402

from helpers import make_fd  # noqa: E402


@pytest.fixture
def fd():
    """Fresh, trained framework (function scoped: tests may mutate it)."""
    return make_fd()


@pytest.fixture
def fd_untrained():
    return make_fd(train=False)


@pytest.fixture(scope="session")
def fd_shared():
    """Read-only trained framework shared by tests that do not mutate state."""
    return make_fd()
