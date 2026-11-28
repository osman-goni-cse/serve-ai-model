import numpy as np
import openvino as ov


def test_dummy_model_contract(dummy_model_path):
    assert dummy_model_path.exists()
    assert dummy_model_path.with_suffix(".bin").exists()

    model = ov.Core().read_model(dummy_model_path)
    assert list(model.input(0).get_shape()) == [1, 3, 224, 224]
    assert list(model.output(0).get_shape()) == [1, 2]


def test_dummy_model_outputs_probabilities(dummy_model_path):
    compiled = ov.Core().compile_model(dummy_model_path, "CPU")
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    out = compiled(x)[compiled.output(0)]
    assert out.shape == (1, 2)
    assert np.all((out >= 0) & (out <= 1))
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-3)  # CPU plugin may run in f16 on ARM
