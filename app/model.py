import logging
from pathlib import Path

import numpy as np
import openvino as ov

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the OpenVINO model cannot be loaded."""


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class SpoofModel:
    """Loads an OpenVINO IR once and returns a 'real' probability per image.

    Expects an NCHW image input and an [N, num_classes] output (probabilities or logits).
    """

    def __init__(self, model_path: Path, device: str = "CPU", real_class_index: int = 1):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise ModelLoadError(f"model file not found: {model_path}")

        core = ov.Core()
        try:
            model = core.read_model(model_path)
        except Exception as exc:
            raise ModelLoadError(f"failed to read model {model_path}: {exc}") from exc

        shape = model.input(0).get_partial_shape()
        if shape.rank.get_length() != 4:
            raise ModelLoadError(f"expected a 4D NCHW input, got {shape}")
        self.input_size = shape[2].get_length()

        # Allow N images per inference; fall back to batch=1 if the graph can't be reshaped.
        self.dynamic_batch = True
        try:
            model.reshape({model.input(0): [-1, *[d for d in shape][1:]]})
        except Exception:
            logger.warning("model does not support dynamic batch; inferring one image at a time")
            self.dynamic_batch = False

        self.name = model.get_friendly_name() or model_path.stem
        self.real_class_index = real_class_index
        self._compiled = core.compile_model(model, device)
        logger.info("loaded model %s on %s (input %s)", self.name, device, shape)

    def predict(self, batch: np.ndarray) -> list[float]:
        """batch: float32 [N, 3, H, W]. Returns N probabilities that the face is real."""
        if self.dynamic_batch:
            outputs = self._infer(batch)
        else:
            outputs = np.concatenate([self._infer(batch[i : i + 1]) for i in range(len(batch))])

        if not (
            np.all((outputs >= 0) & (outputs <= 1)) and np.allclose(outputs.sum(1), 1, atol=1e-2)
        ):
            outputs = _softmax(outputs)  # model returned logits
        return outputs[:, self.real_class_index].astype(float).tolist()

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        # A fresh infer request per call keeps this safe under concurrent requests.
        request = self._compiled.create_infer_request()
        request.infer({0: batch})
        return request.get_output_tensor(0).data.reshape(len(batch), -1).copy()
