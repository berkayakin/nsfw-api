# See: https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-no-implicit-reexport
from ._image import Preprocessing as Preprocessing
from ._image import preprocess_image as preprocess_image
from ._inference import Aggregation
from ._inference import predict_image as predict_image
from ._inference import predict_images as predict_images
from ._inference import predict_video_frames as predict_video_frames
from ._onnx import OnnxModel as OnnxModel


def __getattr__(name):  # type: ignore
    # Loads Keras and TensorFlow (about 1 GB of memory), so only when it's asked for
    if name == "make_open_nsfw_model":
        from ._model import make_open_nsfw_model
        return make_open_nsfw_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.11.0"
__author__ = "Bosco Yung"
__license__ = "MIT"
