"""
            Sunday Decemeber 27, 2026 
This is the Neuron class 
A Neuron for a CNN take inn a x input features, 

    Weights: Weights, a value for each part of the input vector to decide the the weight 
            of each part of the input. Kernal is a arry of float variables 


"""

import numpy as np
import math # For activation function decision 




def relu(z):
    return max(0, z)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def tanh(z):
    z = (math.exp(z) - math.exp(-z)) / (math.exp(z) + math.exp(-z))
    return z 



class Neuron:

    def __init__(self, Num_Weights, Bias=0, Activation=relu): # initialize / constructor 
        self.Weights = np.random.uniform(-1, 1, Num_Weights)
        self.Num_Weights = Num_Weights
        self.Bias = Bias
        self.Activation = Activation

    def __repr__(self):
        return f"Number of weights: {self.Num_Weights}, Bias = {self.Bias}, Activation = {self.Activation}\n"


    def forward(self, Input_Vector):
        z = np.dot(self.Weights, Input_Vector) + self.Bias
        z = self.Activation(z) # currently Uses Relu 
        return z 


