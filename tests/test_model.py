import numpy as np
import pytest

from app.model import ModelLoadError, SpoofModel


@pytest.fixture(scope="module")
def model(dummy_model_path):
    return SpoofModel(dummy_model_path)


def test_reads_input_size(model):
    assert model.input_size == 224
    assert model.dynamic_batch


@pytest.mark.parametrize("n", [1, 5])
def test_predict_returns_one_score_per_image(model, n):
    batch = np.random.default_rng(0).standard_normal((n, 3, 224, 224)).astype(np.float32)
    scores = model.predict(batch)
    assert len(scores) == n
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)


def test_batch_matches_single_inference(model):
    batch = np.random.default_rng(1).standard_normal((3, 3, 224, 224)).astype(np.float32)
    batched = model.predict(batch)
    single = [model.predict(batch[i : i + 1])[0] for i in range(3)]
    np.testing.assert_allclose(batched, single, atol=1e-3)


def test_real_class_index_selects_column(dummy_model_path):
    batch = np.zeros((1, 3, 224, 224), dtype=np.float32) + 0.7
    real = SpoofModel(dummy_model_path, real_class_index=1).predict(batch)[0]
    spoof = SpoofModel(dummy_model_path, real_class_index=0).predict(batch)[0]
    assert real == pytest.approx(1 - spoof, abs=1e-3)


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        SpoofModel(tmp_path / "nope.xml")


def test_corrupt_model_raises(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<not a model>")
    with pytest.raises(ModelLoadError):
        SpoofModel(bad)
