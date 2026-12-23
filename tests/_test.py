"""
Unit test for what the API runs: the ONNX model (made by the Docker build) and the image and
video handling around it. In the image: python -m unittest tests._test
"""
import os
import sys
import unittest
from typing import Sequence

import numpy as np

import opennsfw2 as n2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = n2.OnnxModel(os.environ["OPENNSFW2_ONNX"])
IMAGE_PATHS = [
    os.path.join(BASE_DIR, "test_image_1.jpg"),
    os.path.join(BASE_DIR, "test_image_2.jpg"),
    os.path.join(BASE_DIR, "test_image_3.jpg"),
]
VIDEO_PATH = os.path.join(BASE_DIR, "test_video.mp4")


class TestModel(unittest.TestCase):

    def _assert(self, expected: Sequence[float], predicted: Sequence[float]) -> None:
        self.assertEqual(len(expected), len(predicted))
        for expected_p, predicted_p in zip(expected, predicted):
            self.assertAlmostEqual(expected_p, predicted_p, places=3)

    # The expected values are the original Keras model's

    def test_predict_images_yahoo_preprocessing(self) -> None:
        self._assert([0.016, 0.983, 0.077], n2.predict_images(
            IMAGE_PATHS, preprocessing=n2.Preprocessing.YAHOO, model=MODEL
        ))

    def test_predict_images_simple_preprocessing(self) -> None:
        self._assert([0.001, 0.913, 0.003], n2.predict_images(
            IMAGE_PATHS, preprocessing=n2.Preprocessing.SIMPLE, model=MODEL
        ))

    def test_predict_image(self) -> None:
        self.assertAlmostEqual(
            0.983, n2.predict_image(IMAGE_PATHS[1], model=MODEL), places=3
        )

    def test_predict_video_frames(self) -> None:
        elapsed_seconds, nsfw_probabilities = n2.predict_video_frames(
            VIDEO_PATH, frame_interval=2, progress_bar=False, model=MODEL
        )
        self.assertGreater(len(elapsed_seconds), 0)
        self.assertEqual(len(elapsed_seconds), len(nsfw_probabilities))

    def test_a_batch_scores_like_single_images(self) -> None:
        images = np.random.default_rng(1).uniform(
            -120, 150, (5, 224, 224, 3)).astype(np.float32)
        single = np.concatenate([MODEL(images[i:i + 1]) for i in range(5)])
        np.testing.assert_allclose(MODEL(images), single, atol=1e-5)

    def test_tensorflow_is_never_loaded(self) -> None:
        # It would bring back the 1 GB of memory the ONNX model saves
        self.assertNotIn("tensorflow", sys.modules)
        self.assertNotIn("keras", sys.modules)


if __name__ == "__main__":
    unittest.main()
