"""
Turns the Open-NSFW Keras weights (.h5) into an ONNX model, without TensorFlow or Keras.

    python tools/convert_to_onnx.py open_nsfw_weights.h5 open_nsfw.onnx

The Docker build runs this. It writes out the same network as opennsfw2/_model.py layer by
layer, so the two must be changed together. tests/compare_with_keras.py checks that both give
the same scores.
"""
import sys

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# (filters are read from the weights; only the shape of the network is needed here)
STAGES = [(1, 3), (2, 4), (2, 6), (2, 3)]  # (stride of the first block, number of blocks)
BN_EPSILON = 1e-05  # Default used in Caffe.


def read_weights(path):
    """{layer: {"kernel": array, ...}} whatever way Keras nested the file."""
    weights = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset):
            parts = name.split("/")
            weights.setdefault(parts[-2], {})[parts[-1].split(":")[0]] = np.array(item, np.float32)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return weights


class Graph:
    def __init__(self, weights):
        self.weights, self.used = weights, set()
        self.nodes, self.constants = [], []

    def constant(self, name, value):
        self.constants.append(numpy_helper.from_array(np.ascontiguousarray(value), name))
        return name

    def layer(self, name, *keys):
        self.used.add(name)
        assert set(self.weights[name]) == set(keys), (name, sorted(self.weights[name]))
        return [self.weights[name][k] for k in keys]

    def node(self, op, inputs, output, **attributes):
        self.nodes.append(helper.make_node(op, inputs, [output], name=output, **attributes))
        return output

    def conv(self, x, name, stride, pad):
        kernel, bias = self.layer(name, "kernel", "bias")
        return self.node(
            "Conv",
            [x, self.constant(f"{name}.kernel", kernel.transpose(3, 2, 0, 1)),
             self.constant(f"{name}.bias", bias)],
            name, strides=[stride, stride], pads=[pad] * 4)

    def batch_norm(self, x, name):
        keys = ("gamma", "beta", "moving_mean", "moving_variance")
        values = self.layer(name, *keys)
        return self.node(
            "BatchNormalization",
            [x] + [self.constant(f"{name}.{k}", v) for k, v in zip(keys, values)],
            name, epsilon=BN_EPSILON)

    def block(self, x, stage, block, stride):
        name = f"stage{stage}_block{block}"
        shortcut = x
        if block == 0:
            shortcut = self.conv(x, f"conv_{name}_proj_shortcut", stride, 0)
            shortcut = self.batch_norm(shortcut, f"bn_{name}_proj_shortcut")
        for part, part_stride, pad in (("2a", stride, 0), ("2b", 1, 1), ("2c", 1, 0)):
            x = self.conv(x, f"conv_{name}_branch{part}", part_stride, pad)
            x = self.batch_norm(x, f"bn_{name}_branch{part}")
            if part != "2c":
                x = self.node("Relu", [x], f"relu_{name}_{part}")
        x = self.node("Add", [x, shortcut], f"add_{name}")
        return self.node("Relu", [x], f"relu_{name}")


def convert(weights):
    g = Graph(weights)
    x = g.node("Transpose", ["input"], "nchw", perm=[0, 3, 1, 2])
    x = g.node("Relu", [g.batch_norm(g.conv(x, "conv_1", 2, 3), "bn_1")], "relu_1")
    # TensorFlow's "same" padding puts the odd pixel at the end
    x = g.node("MaxPool", [x], "pool_1", kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 1, 1])
    for stage, (stride, blocks) in enumerate(STAGES):
        for block in range(blocks):
            x = g.block(x, stage, block, stride if block == 0 else 1)
    x = g.node("Flatten", [g.node("GlobalAveragePool", [x], "pool_2")], "features")
    kernel, bias = g.layer("fc_nsfw", "kernel", "bias")
    x = g.node("Gemm", [x, g.constant("fc_nsfw.kernel", kernel),
                        g.constant("fc_nsfw.bias", bias)], "fc_nsfw")
    g.node("Softmax", [x], "predictions", axis=1)

    unused = set(weights) - g.used
    if unused:
        raise SystemExit(f"weights that no layer uses: {sorted(unused)}")

    model = helper.make_model(
        helper.make_graph(
            g.nodes, "open_nsfw",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 224, 224, 3])],
            [helper.make_tensor_value_info("predictions", TensorProto.FLOAT, ["n", 2])],
            g.constants),
        opset_imports=[helper.make_opsetid("", 17)], producer_name="opennsfw2-api")
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(convert(read_weights(sys.argv[1])), sys.argv[2])
