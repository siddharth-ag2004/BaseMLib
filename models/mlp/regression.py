import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import wandb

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
        self.min_delta = 1e-6
        self.patience = 5
        self.best_val_loss = np.inf
        self.assign_params()

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, a):
        return (a > 0).astype(int)

    def linear(self, z):
        return z

    def linear_derivative(self, a):
        return np.ones_like(a)

    def activation(self, z):
        if self.activation_function == "sigmoid":
            return self.sigmoid(z)
        elif self.activation_function == "relu":
            return self.relu(z)
    
    def derivative(self, a):
        if self.activation_function == "sigmoid":
            return self.sigmoid_derivative(a)
        elif self.activation_function == "relu":
            return self.relu_derivative(a)

    def initialize_weights(self, input_dim, output_dim):
        return np.random.uniform(-0.1, 0.1, (input_dim, output_dim))

    def initialize_biases(self, output_dim):
        return np.zeros((output_dim,))

    def assign_params(self):
        self.weights.append(self.initialize_weights(self.input_size, self.neurons_per_layer[0]))
        self.biases.append(self.initialize_biases(self.neurons_per_layer[0]))
        for i in range(1, len(self.neurons_per_layer)):
            self.weights.append(self.initialize_weights(self.neurons_per_layer[i - 1], self.neurons_per_layer[i]))
            self.biases.append(self.initialize_biases(self.neurons_per_layer[i]))
        
        self.weights.append(self.initialize_weights(self.neurons_per_layer[-1], self.output_size))
        self.biases.append(self.initialize_biases(self.output_size))

    def forward_propagation(self, x):
        activations = [x]
        for layer in range(len(self.neurons_per_layer)):
            z = np.dot(activations[-1], self.weights[layer]) + self.biases[layer]
            a = self.activation(z)
            activations.append(a)
        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        output = z  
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
        return np.mean((y_true - y_pred) ** 2)

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        if x_val is not None and y_val is not None:
            wandb.init(project="mlp_regression", name="MLP_training_run")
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

            train_loss = self.evaluate(x_train, y_train)
            if x_val is not None and y_val is not None:
                val_loss = self.evaluate(x_val, y_val)
                wandb.log({"Epoch": epoch+1, "Train Loss": train_loss, "Validation Loss": val_loss})
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.no_improvement_count = 0
                else:
                    self.no_improvement_count += 1

                if self.no_improvement_count >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    self.early_stop = True
                    break
                    
            # else:
            #     print(f"Epoch {epoch+1}/{self.epochs}, Loss: {train_loss}")

    def evaluate(self, x, y):
        y_pred = self.forward_propagation(x)[-1]
        loss = self.compute_loss(y, y_pred)
        return loss

    def predict(self, x):
        return self.forward_propagation(x)[-1]

def handle_missing_data(df):
    imputer = SimpleImputer(strategy="mean")
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    return df_imputed

df = pd.read_csv("../../data/HousingData.csv")
df = handle_missing_data(df)
x = df.drop(columns=["MEDV"]).values
y = df["MEDV"].values.reshape(-1, 1)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
x_val = scaler.transform(x_val)

mlp = MLP(
    input_size=x_train.shape[1],
    output_size=1, 
    hidden_layers=4,
    neurons_per_layer=[64, 64, 64, 64],
    learning_rate=0.01,
    activation_function="relu", 
    optimizer="mini-batch", 
    batch_size=32, 
    epochs=200,
)

mlp.fit(x_train, y_train, x_val, y_val)

y_pred = mlp.predict(x_test)

mse = np.mean((y_test - y_pred) ** 2)
print(f"Mean Squared Error: {mse}")

mae = np.mean(np.abs(y_test - y_pred))
print(f"Mean Absolute Error: {mae}")