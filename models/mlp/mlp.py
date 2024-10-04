import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Create a class where you can modify and access the learning rate, activa- tion function, optimizers, number of hidden layers and neurons per layer, batch size, number of epochs. (5)
# 2. Implement methods for forward propagation, backpropagation, training, early stopping, as well as methods for fitting and predicting data. Adhere to the standard naming convention of fit and predict. (5)
# 3. Different activation functions introduce non-linearity to the model and affect the learning process. Implement the Sigmoid, Tanh, and ReLU activation functions and make them easily interchangeable within your MLP framework. Also include a Linear layer for comparison purposes. (5)
# 4. Optimizationtechniquesdictatehowtheneuralnetworkupdatesitsweights during training. Implement methods for the Stochastic Gradient Descent
# 4
# (SGD), Batch Gradient Descent, and Mini-Batch Gradient Descent algo- rithms from scratch, ensuring that they can be employed within your MLP architecture. (5)
# 5. Unit tests for gradient checking can help you debug your code and vali- date the correctness of your model by verifying the computed gradients. Implement a method to evaluate the accuracy of these gradients. (5)

class MLP:
    def __init__(self, learning_rate, activation_function, optimizer, hidden_layers, neurons_per_layer, batch_size, epochs):
        self.learning_rate = learning_rate  
        self.activation_function = activation_function
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
        # self.optimizer = optimizer

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def tanh(self, z):
        return np.tanh(z)
    
    def ReLU(self, z):
        return np.maximum(0, z)
    
    def assign_weights(self):
        return 2*np.random.rand(self.neurons_per_layer, self.neurons_per_layer) - 1
    


    def assign_params(self):
        self.weights = []
        self.biases = []
        self.weights = self.assign_weights()
        self.biases = np.zeros(self.neurons_per_layer)


    def forward_propagation(self, x):
        pass

    def backpropagation(self, x, y):
        pass

    def train(self, x, y):
        pass

    def fit(self, x, y):
        pass
    
    def predict(self, x):
        pass