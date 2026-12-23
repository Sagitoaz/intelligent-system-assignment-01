"""Kiểm tra mạng sáu lớp: bản NumPy tự viết phải khớp PyTorch và Keras khi dùng chung trọng số, và gradient phải đúng."""

import numpy as np
import torch

from tieuluan.ch2_ml.models import NumpyMLP, gradient_check, he_init, keras_mlp, torch_mlp
from tieuluan.ch3_cnn import exp_deep as cnn
from tieuluan.ch4_rnn import exp_deep as rnn
from tieuluan.ch4_rnn.numpy_lstm import DeepLSTM
from tieuluan.ch4_rnn.numpy_lstm import gradient_check as lstm_gradient_check

RNG = np.random.default_rng(0)


def test_mlp_six_layers_same_output():
    sizes = [52, 64, 64, 32, 32, 16, 1]
    init, x = he_init(sizes, seed=1), RNG.normal(size=(20, 52)).astype(np.float32)
    ours = NumpyMLP(sizes, params=init).predict(x.astype(np.float64))
    assert len(init) == 6
    np.testing.assert_allclose(torch.sigmoid(torch_mlp(sizes, params=init)(torch.from_numpy(x))).detach().numpy()[:, 0], ours, atol=1e-5)
    np.testing.assert_allclose(keras_mlp(sizes, params=init).predict(x, verbose=0)[:, 0], ours, atol=1e-5)


def test_mlp_gradient():
    assert gradient_check(sizes=(5, 6, 6, 5, 5, 4, 1))["max_rel_error"] < 1e-3


def test_cnn_six_layers_same_output_and_gradient():
    x, y = RNG.random((8, 3, 28, 28), dtype=np.float32), RNG.integers(0, 7, 8)
    net = cnn.DeepCNN(3, 28, 7)
    assert len(net.trainable()) == 6
    ours = net.forward(x)
    np.testing.assert_allclose(cnn.torch_deep(3, 28, 7, net)(torch.from_numpy(x)).detach().numpy(), ours, atol=1e-4)
    np.testing.assert_allclose(cnn.keras_deep(3, 28, 7, net).predict(x.transpose(0, 2, 3, 1), verbose=0), ours, atol=1e-4)
    assert cnn.gradient_gap(net, x, y) < 1e-4


def test_lstm_six_layers_same_output_and_gradient():
    x = RNG.normal(size=(8, 10, 2)).astype(np.float32)
    net = DeepLSTM(2, rnn.HIDDEN)
    assert len(net.trainable()) == 6
    ours = net.forward(x)
    np.testing.assert_allclose(rnn.torch_deep(2, net)(torch.from_numpy(x)).detach().numpy(), ours, atol=1e-5)
    np.testing.assert_allclose(rnn.keras_deep(10, 2, net).predict(x, verbose=0)[:, 0], ours, atol=1e-5)
    assert lstm_gradient_check()["max_rel_error"] < 1e-3
