import numpy as np 
import math 
from CNN.Layer import Layer



class Network:

    # array = [Num of Inputs, size of layer 1, size of layer 2, size of layer 3, ...., size of layer n]

    def __init__(self, array: list):
        # Initlizing the layers 
        self.array = array
        self.network = list()

        for i in range(len(array) - 1):
            self.network.append(Layer(array[i+1], array[i]))

    def Propforward(self, Input_Vector):
        Output = Input_Vector
        for i in range(len(self.array) - 1):
            Output = self.network[i].forward(Output)

        return Output
            