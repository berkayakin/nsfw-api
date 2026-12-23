"""
The Open NSFW model on ONNX Runtime: the same network and weights as _model.py, without
TensorFlow, which held about 1 GB of memory just to score a few images.
"""
import numpy as np
import onnxruntime as ort  # type: ignore

from ._typing import NDFloat32Array


class OnnxModel:
    """Pass it as `model` to predict_image, predict_images or predict_video_frames."""

    def __init__(self, path: str, threads: int = 2) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Give memory back after each run instead of keeping the largest run's
        options.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(
            path, options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, images: NDFloat32Array) -> NDFloat32Array:
        return self._session.run(
            ["predictions"], {"input": np.asarray(images, np.float32)}
        )[0]

    def predict(
            self, images: NDFloat32Array, batch_size: int = 8, verbose: int = 0
    ) -> NDFloat32Array:
        # pylint: disable=unused-argument
        return np.concatenate([
            self(images[i: i + batch_size])
            for i in range(0, len(images), batch_size)
        ])
