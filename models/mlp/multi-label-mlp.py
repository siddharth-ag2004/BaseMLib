import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import log_loss
import wandb

class MLP_MultiLabel:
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
        return np.random.uniform(-1, 1, (input_dim, output_dim))

    def initialize_biases(self, output_dim):
        return np.zeros((output_dim,))

    def assign_params(self):
        self.weights.append(
            self.initialize_weights(self.input_size, self.neurons_per_layer[0])
        )
        self.biases.append(self.initialize_biases(self.neurons_per_layer[0]))
        for i in range(1, len(self.neurons_per_layer)):
            self.weights.append(
                self.initialize_weights(self.neurons_per_layer[i - 1], self.neurons_per_layer[i])
            )
            self.biases.append(self.initialize_biases(self.neurons_per_layer[i]))
        self.weights.append(
            self.initialize_weights(self.neurons_per_layer[-1], self.output_size)
        )
        self.biases.append(self.initialize_biases(self.output_size))

    def forward_propagation(self, x):
        activations = [x]
        for layer in range(len(self.neurons_per_layer)):
            z = np.dot(activations[-1], self.weights[layer]) + self.biases[layer]
            a = self.activation(z)
            activations.append(a)

        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        output = self.sigmoid(z) 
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

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        if x_val is not None and y_val is not None:
            wandb.init(project="mlp_multilabel_advertisement", name="MLP_multi_label_training_run")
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
            if x_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(x_val, y_val)
                wandb.log({"train_loss": train_loss, "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc})

    def evaluate(self, x, y):
        y_pred = self.forward_propagation(x)[-1]
        loss = self.calculate_loss(y, y_pred)
        accuracy = self.calculate_accuracy(y, y_pred)
        return loss, accuracy

    def calculate_loss(self, y_true, y_pred):
        return log_loss(y_true, y_pred)

    def calculate_accuracy(self, y_true, y_pred):
        y_pred_class = (y_pred > 0.5).astype(int)  # Use a threshold for multi-label
        return np.mean(np.all(y_pred_class == y_true, axis=1))

    def predict(self, x):
        activations = self.forward_propagation(x)
        return (activations[-1] > 0.5).astype(int)  # Use a threshold for multi-label predictions

df = pd.read_csv("../../data/advertisement.csv")

# Print the columns to debug
print("Columns in the DataFrame:", df.columns)
#columns:
print(df.columns)   

X = df.drop(columns=['labels'])  # Drop the labels column, assuming it's the target column
y = df['labels'].str.split(' ')

X = pd.get_dummies(X)

# Use MultiLabelBinarizer for the multi-label output (y)
mlb = MultiLabelBinarizer()
y = mlb.fit_transform(y)

# Step 4: Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Standardize the input features (X)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Step 6: Initialize the MLP_MultiLabel model
input_size = X_train.shape[1]  # Number of input features
output_size = y_train.shape[1]  # Number of labels
hidden_layers = 2  # You can change the number of hidden layers
neurons_per_layer = [64, 32]  # Example neurons per layer
learning_rate = 0.001  # Adjust as necessary
activation_function = "relu"  # Can be "relu" or "sigmoid"
optimizer = "batch"  # Can be "SGD", "mini-batch", or "batch"
batch_size = 32  # For mini-batch or batch training
epochs = 100  # Number of training epochs

# Create an instance of the model
mlp_model = MLP_MultiLabel(
    input_size=input_size,
    output_size=output_size,
    hidden_layers=hidden_layers,
    neurons_per_layer=neurons_per_layer,
    learning_rate=learning_rate,
    activation_function=activation_function,
    optimizer=optimizer,
    batch_size=batch_size,
    epochs=epochs,
)

# Step 7: Train the model
mlp_model.fit(X_train, y_train, x_val=X_val, y_val=y_val)

# Step 8: Evaluate the model
train_loss, train_acc = mlp_model.evaluate(X_train, y_train)
val_loss, val_acc = mlp_model.evaluate(X_val, y_val)

print(f"Training Loss: {train_loss}, Training Accuracy: {train_acc}")
print(f"Validation Loss: {val_loss}, Validation Accuracy: {val_acc}")

# Step 9: Make predictions
y_pred = mlp_model.predict(X_val)
print("Predictions:", y_pred)

# Step 10: Inverse transform the predicted labels to original format
predicted_labels = mlb.inverse_transform(y_pred)
print("Predicted Labels:", predicted_labels)