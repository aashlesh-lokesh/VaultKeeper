"""Step 1 smoke test: the package installs and imports."""

import vaultkeeper


def test_package_imports():
    assert vaultkeeper.__version__ == "0.1.0"
