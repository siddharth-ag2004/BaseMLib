import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


class MLP:
    def __init__(
        self,
        input_size,
        output_size,
        hidden_layers,
        neurons_per_layer,
        learning_rate,
        activation_function,
        optimizer,
        batch_size,
        epochs,
    ):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.learning_rate = learning_rate
        self.activation_function = activation_function
        self.batch_size = batch_size
        self.epochs = epochs
        self.weights = []
        self.biases = []
        self.optimizer = optimizer
        self.assign_params()

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, a):
        return (a > 0).astype(int)

    def tanh(self, z):
        return np.tanh(z)

    def tanh_derivative(self, a):
        return 1 - np.square(a)
    
    def linear(self, z):
        return z

    def linear_derivative(self, a):
        return np.ones_like(a)
    
    def activation(self, z):
        if self.activation_function == "sigmoid":
            return self.sigmoid(z)
        elif self.activation_function == "relu":
            return self.relu(z)
        elif self.activation_function == "tanh":
            return self.tanh(z)
        elif self.activation_function == "linear":
            return self.linear(z)
    
    def derivative(self, a):
        if self.activation_function == "sigmoid":
            return self.sigmoid_derivative(a)
        elif self.activation_function == "relu":
            return self.relu_derivative(a)
        elif self.activation_function == "tanh":
            return self.tanh_derivative(a)
        elif self.activation_function == "linear":
            return self.linear_derivative(a)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def initialize_weights(self, input_dim, output_dim):
        return np.random.uniform(-1, 1, (input_dim, output_dim))

    def initialize_biases(self, output_dim):
        return np.zeros((output_dim,))

    def assign_params(self):
        self.weights.append(
            np.array(
                self.initialize_weights(self.input_size, self.neurons_per_layer[0])
            )
        )
        self.biases.append(np.array(self.initialize_biases(self.neurons_per_layer[0])))
        for i in range(1, len(self.neurons_per_layer)):
            self.weights.append(
                np.array(
                    self.initialize_weights(
                        self.neurons_per_layer[i - 1], self.neurons_per_layer[i]
                    )
                )
            )
            self.biases.append(
                np.array(self.initialize_biases(self.neurons_per_layer[i]))
            )
        self.weights.append(
            np.array(
                self.initialize_weights(self.neurons_per_layer[-1], self.output_size)
            )
        )
        self.biases.append(np.array(self.initialize_biases(self.output_size)))

    def forward_propagation(self, x):
        activations = [x]
        for layer in range(len(self.neurons_per_layer)):
            z = np.dot(activations[-1], self.weights[layer]) + self.biases[layer]
            a = self.activation(z)
            activations.append(a)

        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        output = self.softmax(z)
        activations.append(output)
        return activations

    def backpropagation(self, x, y):
        num_samples = x.shape[0]
        activations = self.forward_propagation(x)
        del_cost = activations[-1] - y
        del_weights = []
        del_biases = []

        for layer in reversed(range(len(self.neurons_per_layer) + 1)):
            del_weights.append(np.dot(activations[layer].T, del_cost) / num_samples)
            del_biases.append(np.sum(del_cost, axis=0) / num_samples)
            if layer > 0:
                del_cost = np.dot(
                    del_cost, self.weights[layer].T
                ) * self.derivative(activations[layer])
        del_weights.reverse()
        del_biases.reverse()
        return del_weights, del_biases

    def update_params(self, del_weights, del_biases):
        for layer in range(len(self.weights)):
            self.weights[layer] -= self.learning_rate * del_weights[layer]
            self.biases[layer] -= self.learning_rate * del_biases[layer]

    def fit(self, x_train, y_train):
        for _ in range(self.epochs):
            if self.optimizer == "mini-batch":
                for i in range(0, x_train.shape[0], self.batch_size):
                    x_batch = x_train[i : i + self.batch_size]
                    y_batch = y_train[i : i + self.batch_size]
                    del_weights, del_biases = self.backpropagation(x_batch, y_batch)
                    self.update_params(del_weights, del_biases)
            elif self.optimizer == "batch":
                del_weights, del_biases = self.backpropagation(x_train, y_train)
                self.update_params(del_weights, del_biases)
            elif self.optimizer == "SGD":
                for i in range(x_train.shape[0]):
                    x_sample = x_train[i].reshape(1, -1)
                    y_sample = y_train[i].reshape(1, -1)
                    del_weights, del_biases = self.backpropagation(x_sample, y_sample)
                    self.update_params(del_weights, del_biases)

    def predict(self, x):
        activations = self.forward_propagation(x)
        return np.argmax(activations[-1], axis=1)


def custom_one_hot(y):
    unique_classes = np.unique(y)
    one_hot_encoded = np.zeros((len(y), len(unique_classes)))
    for i, label in enumerate(y):
        one_hot_encoded[i, unique_classes == label] = 1
    return one_hot_encoded

df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
x = df.drop(columns=["quality", "Id"]).values
y = df["quality"].values.reshape(-1, 1)

y_one_hot = custom_one_hot(y)

x_train, x_test, y_train, y_test = train_test_split(
    x, y_one_hot, test_size=0.2, random_state=42
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

mlp = MLP(
    input_size=x_train.shape[1],
    output_size=y_train.shape[1],
    hidden_layers=2,
    neurons_per_layer=[64, 64],
    learning_rate=0.01,
    activation_function="sigmoid",
    optimizer="batch",
    batch_size=32,
    epochs=100,
)

mlp.fit(x_train, y_train)

y_pred = mlp.predict(x_test)

y_test_int = np.argmax(y_test, axis=1)

accuracy = accuracy_score(y_test_int, y_pred)
print(f"Accuracy: {accuracy}")
print(f"Predicted classes: {y_pred}")
print(f"Actual classes: {y_test_int}")
