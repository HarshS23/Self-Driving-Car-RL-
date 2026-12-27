"""
            Sunday Decemeber 27, 2026 
This is the Neuron class 
A Neuron for a CNN take inn a x input features, 

    Weights: Weights, a value for each part of the input vector to decide the the weight 
            of each part of the input. Kernal is a arry of float variables 

    



"""

import numpy as np
import math # For activation function decision 



class SNeuron:

    def __init__(self, Weights, Bias, Activation): # initialize / constructor 
        self.Weight = Weights
        self.Bias = Bias
        self.Activation = Activation 



