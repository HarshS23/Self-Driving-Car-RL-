import numpy as np
import math
from CNN.Neuron import Neuron

class Layer:

    def __init__(self, Num_Neuron, Num_Inputs):
        self.Num_Neuron = Num_Neuron
        self.Num_Inputs = Num_Inputs

        # Creating the Layer 
        self.hidden_layer = list()
        for neuron in range(Num_Neuron):
            neuron = Neuron(Num_Inputs)
            self.hidden_layer.append(neuron)

    def forward(self, Input_Vector):
        output_vector = list()
        for i in range(self.Num_Neuron):
            output_vector.append(self.hidden_layer[i].forward(Input_Vector))
        return output_vector

#Test 
def main():
    layer = Layer(5,3)