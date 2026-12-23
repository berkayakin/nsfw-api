"""
Checks that the ONNX model gives the original Keras model's scores. Run it after changing
opennsfw2/_model.py or tools/convert_to_onnx.py. It needs TensorFlow, so in a throwaway container:

    docker build -t nsfw_api .
    docker run --rm -v "$PWD":/app nsfw_api sh -c \\
        "pip install -r requirements-keras.txt && python -m tests.compare_with_keras"
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

import opennsfw2 as n2

LIMIT = 1e-4

onnx_model = n2.OnnxModel(os.environ["OPENNSFW2_ONNX"])
keras_model = n2.make_open_nsfw_model()

pictures = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "test_image_*.jpg")))
noise = np.random.default_rng(0).uniform(-120, 150, (32, 224, 224, 3)).astype(np.float32)
images = np.concatenate([
    np.array([n2.preprocess_image(Image.open(p)) for p in pictures]), noise
])

difference = np.abs(
    onnx_model.predict(images) - keras_model.predict(images, verbose=0)
).max()
print(f"{len(images)} images, largest difference {difference:.2e} (limit {LIMIT})")
sys.exit(0 if difference < LIMIT else 1)
