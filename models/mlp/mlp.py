import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss
import matplotlib.pyplot as plt
import wandb
import sys

sys.path.append("../../")
from performance_measures.knn_metrics import Metrics

class MLP:
    def __init__(self, input_size, output_size, hidden_layers, neurons_per_layer, learning_rate, activation_function, optimizer, batch_size, epochs):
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
        self.min_delta = 1e-6
        self.patience = 5
        self.best_val_loss = np.inf
        if self.optimizer == "SGD":
            self.batch_size = 1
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
        self.weights.append(np.array(self.initialize_weights(self.input_size, self.neurons_per_layer[0])))
        self.biases.append(np.array(self.initialize_biases(self.neurons_per_layer[0])))
        for i in range(1, len(self.neurons_per_layer)):
            self.weights.append(np.array(self.initialize_weights(self.neurons_per_layer[i - 1], self.neurons_per_layer[i])))
            self.biases.append(np.array(self.initialize_biases(self.neurons_per_layer[i])))
        self.weights.append(np.array(self.initialize_weights(self.neurons_per_layer[-1], self.output_size)))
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
                del_cost = np.dot(del_cost, self.weights[layer].T) * self.derivative(activations[layer])
        del_weights.reverse()
        del_biases.reverse()
        return del_weights, del_biases

    def update_params(self, del_weights, del_biases):
        for layer in range(len(self.weights)):
            self.weights[layer] -= self.learning_rate * del_weights[layer]
            self.biases[layer] -= self.learning_rate * del_biases[layer]

    def compute_loss(self, y_pred, y_true):
        return log_loss(y_true, y_pred)

    def fit(self, x_train, y_train, x_val=None, y_val=None, is_2_5 = False):
        if x_val is not None and y_val is not None:
            wandb.init(project="mlp_wine_quality", name="MLP_training_run")
        
        loss_list = []
        for epoch in range(self.epochs):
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

            train_loss, train_acc = self.evaluate(x_train, y_train)
            loss_list.append(train_loss)
            if x_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(x_val, y_val)
                wandb.log({"train_loss": train_loss, "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc})
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.no_improvement_count = 0
                else:
                    self.no_improvement_count += 1

                if self.no_improvement_count >= self.patience and is_2_5 == False:
                    print(f"Early stopping at epoch {epoch + 1}")
                    self.early_stop = True
                    break
        if is_2_5:
            return loss_list
    # def get_activations(self, x):
    #     return self.forward_propagation(x)

    def evaluate(self, x, y):
        y_pred = self.forward_propagation(x)[-1]
        loss = self.calculate_loss(y, y_pred)
        accuracy = self.calculate_accuracy(y, y_pred)
        return loss, accuracy

    def calculate_loss(self, y_true, y_pred):
        return log_loss(y_true, y_pred)

    def calculate_accuracy(self, y_true, y_pred):
        y_true_class = np.argmax(y_true, axis=1)
        y_pred_class = np.argmax(y_pred, axis=1)
        return np.mean(y_true_class == y_pred_class)

    def predict(self, x):
        activations = self.forward_propagation(x)
        return np.argmax(activations[-1], axis=1)

    def gradient_check(self, x, y, epsilon=1e-7):
        num_samples = x.shape[0]
        del_weights_analytical, del_biases_analytical = self.backpropagation(x, y)
        original_weights = [np.copy(w) for w in self.weights]
        original_biases = [np.copy(b) for b in self.biases]

        for layer in range(len(self.weights)):
            for i in range(self.weights[layer].shape[0]):
                for j in range(self.weights[layer].shape[1]):
                    self.weights[layer][i, j] = original_weights[layer][i, j] + epsilon
                    loss_pos = self.compute_loss(self.forward_propagation(x)[-1], y)

                    self.weights[layer][i, j] = original_weights[layer][i, j] - epsilon
                    loss_neg = self.compute_loss(self.forward_propagation(x)[-1], y)

                    numerical_gradient = (loss_pos - loss_neg) / (2 * epsilon)

                    self.weights[layer][i, j] = original_weights[layer][i, j]

                    analytical_gradient = del_weights_analytical[layer][i, j]
                    if not np.isclose(numerical_gradient, analytical_gradient, atol=1e-5):
                        print(f"Gradient check failed at layer {layer}, weight ({i}, {j}): "
                              f"analytical {analytical_gradient}, numerical {numerical_gradient}")
                        return False

        for layer in range(len(self.biases)):
            for i in range(self.biases[layer].shape[0]):
                self.biases[layer][i] = original_biases[layer][i] + epsilon
                loss_pos = self.compute_loss(self.forward_propagation(x)[-1], y)

                self.biases[layer][i] = original_biases[layer][i] - epsilon
                loss_neg = self.compute_loss(self.forward_propagation(x)[-1], y)

                numerical_gradient = (loss_pos - loss_neg) / (2 * epsilon)

                self.biases[layer][i] = original_biases[layer][i]

                analytical_gradient = del_biases_analytical[layer][i]
                if not np.isclose(numerical_gradient, analytical_gradient, atol=1e-5):
                    print(f"Gradient check failed at layer {layer}, bias {i}: "
                          f"analytical {analytical_gradient}, numerical {numerical_gradient}")
                    return False
        print("Gradient check passed!")
        return True

def custom_one_hot(y):
    unique_classes = np.unique(y)
    one_hot_encoded = np.zeros((len(y), len(unique_classes)))
    for i, label in enumerate(y):
        one_hot_encoded[i, unique_classes == label] = 1
    return one_hot_encoded


df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
x = df.drop(columns=["quality", "Id"]).values
y = df["quality"].values.reshape(-1, 1)

# df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
# df = df.drop_duplicates(subset="track_name", keep="first")
# #  df = df.drop_duplicates(subset="track_name", keep="first")

# for col in [
#     "duration_ms",
#     "popularity",
#     "tempo",
#     "loudness",
#     "key",
#     "time_signature",
# ]:
#     df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

# numerical_features = [
#     "popularity",
#     "loudness",
#     "speechiness",
#     "acousticness",
#     "instrumentalness",
#     "liveness",
#     "valence",
#     "energy",
#     "danceability",
#     "duration_ms",
#     "tempo",
#     # "time_signature",
#     # "key",
#     # "mode"
# ]

# x = np.column_stack([df[feature].values for feature in numerical_features])
# y = df["track_genre"].values


y_one_hot = custom_one_hot(y)
x_train, x_test, y_train, y_test = train_test_split(x, y_one_hot, test_size=0.2, random_state=43)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=43)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
x_val = scaler.transform(x_val)

# def sweep():
    # print("Sweeping")
wandb.login()
sweep_config = {
    "method": "grid",
    "metric": {"name": "val_accuracy", "goal": "maximize"},
    "parameters": {
        "learning_rate": {"values": [0.01, 0.1]},
        "activation_function": {"values": ["sigmoid", "relu", "tanh"]},
        "optimizer": {"values": ["batch", "mini-batch", "SGD"]},
        "neurons_per_layer": {"values": [[48, 16], [64, 32]]},
        "batch_size": {"values": [32, 128]}
    }
}

def sweep():
    sweep_id = wandb.sweep(sweep_config, project="mlp_wine_quality")
    def sweep_train(config=None):
        with wandb.init(config=config):
            config = wandb.config
            model = MLP(
                input_size=x_train.shape[1],
                output_size=y_train.shape[1],
                hidden_layers=2,
                neurons_per_layer=config.neurons_per_layer,
                learning_rate=config.learning_rate,
                activation_function=config.activation_function,
                optimizer=config.optimizer,
                batch_size=config.batch_size,
                epochs=500
            )
        model.fit(x_train, y_train, x_val=x_val, y_val=y_val)
        metrics = Metrics(np.argmax(y_test, axis=1), model.predict(x_test), np.unique(np.argmax(y_test, axis=1)))
        metrics.compute_metrics()
    wandb.agent(sweep_id, function=sweep_train)

def normal_classification():
    model = MLP(    
        input_size=x_train.shape[1],
        output_size=y_train.shape[1],
        hidden_layers=2,
        neurons_per_layer=[48, 16],
        learning_rate=0.01,
        activation_function="sigmoid",
        optimizer="mini-batch",
        batch_size=32,
        epochs=500
    )
    model.fit(x_train, y_train, x_val, y_val)
    # model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_test_int = np.argmax(y_test, axis=1)

    # for i in range(6):
    #     print(f"Class {i} accuracy: {np.mean(y_test_int[y_test_int == i] == y_pred[y_test_int == i])}")
    metrics = Metrics(y_test_int, y_pred, np.unique(y_test_int))
    metrics.compute_metrics()
    # check gradient
    model.gradient_check(x_train, y_train)




def run_2_5():
    activation_functions = ["sigmoid", "relu", "tanh", "linear"]
    learning_rate = 0.01
    neurons_per_layer = [48, 16]
    optimizer = "mini-batch"
    batch_size = 32
    epochs = 1000
    history = {}

    for activation in activation_functions:
        model = MLP(
            input_size=x_train.shape[1],
            output_size=y_train.shape[1],
            hidden_layers=2,
            neurons_per_layer=neurons_per_layer,
            learning_rate=learning_rate,
            activation_function=activation,
            optimizer=optimizer,
            batch_size=batch_size,
            epochs=epochs
        )
        history[activation] = model.fit(x_train, y_train, x_val, y_val, is_2_5=True)

    plt.figure(figsize=(10, 6))
    for activation in activation_functions:
        plt.plot(history[activation], label=f'{activation} Loss')
    plt.title('Loss vs Epochs for Different Activation Functions')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig("../../assignments/3/figures/non_linearity.png")
    plt.show()

    history = {}
    activation = "sigmoid"
    learning_rates = [0.001, 0.01, 0.1, 2]
    for learning_rate in learning_rates:
        model = MLP(
            input_size=x_train.shape[1],
            output_size=y_train.shape[1],
            hidden_layers=2,
            neurons_per_layer=neurons_per_layer,
            learning_rate=learning_rate,
            activation_function=activation,
            optimizer=optimizer,
            batch_size=batch_size,
            epochs=epochs
        )
        history[learning_rate] = model.fit(x_train, y_train, x_val, y_val, is_2_5=True)

    plt.figure(figsize=(10, 6))
    for learning_rate in learning_rates:
        plt.plot(history[learning_rate], label=f'{learning_rate} Loss')

    plt.title('Loss vs Epochs for Different Learning Rates')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig("../../assignments/3/figures/learning_rate.png")
    plt.show()

    history = {}
    learning_rate = 0.01
    batch_sizes = [32, 64, 128, x_train.shape[0]]

    for batch_size in batch_sizes:
        model = MLP(
            input_size=x_train.shape[1],
            output_size=y_train.shape[1],
            hidden_layers=2,
            neurons_per_layer=neurons_per_layer,
            learning_rate=learning_rate,
            activation_function=activation,
            optimizer=optimizer,
            batch_size=batch_size,
            epochs=epochs
        )
        history[batch_size] = model.fit(x_train, y_train, x_val, y_val, is_2_5=True)

    plt.figure(figsize=(10, 6))
    for batch_size in batch_sizes:
        plt.plot(history[batch_size], label=f'{batch_size} Loss')

    plt.title('Loss vs Epochs for Different Batch Sizes')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig("../../assignments/3/figures/batch_size.png")
    plt.show()

# run_2_5()

# normal_classification()
# sweep()