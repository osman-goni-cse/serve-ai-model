"""Build a tiny OpenVINO IR with the same contract as the real anti-spoof model.

Input:  "input"  float32 [1, 3, H, W]  (normalized NCHW image)
Output: "output" float32 [1, 2]        softmax over [spoof, real]

The graph is: mean over H,W -> MatMul(3x2) -> Softmax. It is only for development and tests.

Usage: python scripts/make_dummy_model.py <output_dir> [--size 224]
"""

import argparse
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops


def build_dummy_model(size: int = 224) -> ov.Model:
    image = ops.parameter([1, 3, size, size], np.float32, name="input")
    pooled = ops.reduce_mean(image, ops.constant(np.array([2, 3], dtype=np.int64)), False)
    weights = ops.constant(np.array([[-1.0, 1.0], [0.5, -0.5], [-0.5, 0.5]], dtype=np.float32))
    logits = ops.matmul(pooled, weights, False, False)
    probs = ops.softmax(logits, 1)
    probs.output(0).get_tensor().set_names({"output"})
    return ov.Model([probs], [image], "dummy_antispoof")


def save_dummy_model(output_dir: Path, size: int = 224) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = output_dir / "model.xml"
    ov.save_model(build_dummy_model(size), xml_path)
    return xml_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    print(save_dummy_model(args.output_dir, args.size))
