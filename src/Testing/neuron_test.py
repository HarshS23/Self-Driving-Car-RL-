from CNN.Neuron import Neuron, relu
import numpy as np


# Neuron input = [Number of weights, Bias=0, Activation = relu]


def test_init():
    n = Neuron(5)

    assert len(n.Weights) == 5 , "Len of wieghts is wrong "
    assert n.Bias == 0, "Bias is not 0 "
    assert n.Activation == relu, "Activation is not relu "

def test_forward():
    n = Neuron(3, 1)                      # 3 weights, bias 1
    n.Weights = np.array([1, -2, 0.5])    # replace the random ones

    assert n.forward(np.array([2, 1, 4])) == 3

def test_forward_negative_gives_zero():
    n = Neuron(2)
    n.Weights = np.array([-1, -1])

    assert n.forward(np.array([2, 3])) == 0