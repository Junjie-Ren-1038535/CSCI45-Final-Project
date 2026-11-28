
import numpy as np


def create_inputs(size, dtype):

    # Deterministic inputs shared with Julia.
    # No language-specific random generator.

    indices = np.arange(
        size * size,
        dtype=np.int64,
    )

    a = (
        ((indices * 17 + 13) % 257 - 128)
        / 128.0
    ).astype(dtype).reshape(
        size, size, order="F"
    )

    b = (
        ((indices * 29 + 7) % 251 - 125)
        / 125.0
    ).astype(dtype).reshape(
        size, size, order="F"
    )

    bias = (
        ((np.arange(size) * 11) % 31 - 15)
        / 15.0
    ).astype(dtype)

    return a, b, bias


def matrix_multiply(a, b):
    return a @ b


def matrix_add(a, b):
    return a + b


def relu(a):
    return np.maximum(a, 0)


def softmax(a):

    shifted = a - np.max(
        a,
        axis=1,
        keepdims=True,
    )

    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=1,
        keepdims=True,
    )


def linear_forward(a, b, bias):
    return a @ b + bias


def mean_squared_error(a, b):
    return np.mean((a - b) ** 2)


def build_operations(a, b, bias):

    return {
        "matmul": lambda: matrix_multiply(a, b),
        "addition": lambda: matrix_add(a, b),
        "relu": lambda: relu(a),
        "softmax": lambda: softmax(a),
        "linear": lambda: linear_forward(a, b, bias),
        "mse": lambda: mean_squared_error(a, b),
    }
