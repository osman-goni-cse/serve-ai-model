from pathlib import Path

import pytest

from scripts.make_dummy_model import save_dummy_model


@pytest.fixture(scope="session")
def dummy_model_path(tmp_path_factory) -> Path:
    return save_dummy_model(tmp_path_factory.mktemp("model"))
