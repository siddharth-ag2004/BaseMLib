import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import log_loss
import sys

sys.path.append("../../")

from performance_measures.knn_metrics import Metrics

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
        self.min_delta = 1e-8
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
        # if x_val is not None and y_val is not None:
        #     wandb.init(project="mlp_multilabel_advertisement", name="MLP_multi_label_training_run")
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

            # train_loss, train_acc = self.evaluate(x_train, y_train)
            # if x_val is not None and y_val is not None:
            #     val_loss, val_acc = self.evaluate(x_val, y_val)
            #     wandb.log({"train_loss": train_loss, "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc})
            val_loss, val_acc = self.evaluate(x_val, y_val)
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1

            if self.no_improvement_count >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                self.early_stop = True
                break

    def evaluate(self, x, y):
        y_pred = self.forward_propagation(x)[-1]
        loss = self.calculate_loss(y, y_pred)
        accuracy = self.calculate_accuracy(y, y_pred)
        return loss, accuracy

    def calculate_loss(self, y_true, y_pred):
        return log_loss(y_true, y_pred)

    def calculate_accuracy(self, y_true, y_pred):
        y_pred_class = (y_pred > 0.5).astype(int)

        correct_matches = np.sum(y_pred_class == y_true)
        total_comparisons = y_true.shape[0] * y_true.shape[1]
        soft_accuracy = correct_matches / total_comparisons
        print("Soft Accuracy (Accuracy1):", soft_accuracy)
        
        exact_matches = np.all(y_pred_class == y_true, axis=1)
        exact_accuracy = np.mean(exact_matches)
        print("Exact Match Accuracy (Accuracy2):", exact_accuracy)
        
        return correct_matches / total_comparisons


    def predict(self, x):
        activations = self.forward_propagation(x)
        return (activations[-1] > 0.5).astype(int)

def run_multi_label():

    df = pd.read_csv("../../data/advertisement.csv")

    print("Columns in the DataFrame:", df.columns)
    print(df.columns)   

    X = df.drop(columns=['labels'])
    y = df['labels'].str.split(' ')

    X = pd.get_dummies(X)

    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    # X_train = X
    # y_train = y
    # X_val = X
    # y_val = y

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    
    # hidden_layers = [2]
    # neurons_per_layer = [[48, 16],[32,32]]
    # learning_rate = [0.1, 0.01]
    # activation_function = ["sigmoid", "relu"]
    # optimizer = ["mini-batch", "batch", "SGD"]
    # batch_size = [128, 256]

    input_size = X_train.shape[1]  
    output_size = y_train.shape[1]  
    hidden_layers = 2
    neurons_per_layer = [48, 16]
    learning_rate = 0.1 
    activation_function = "sigmoid" 
    optimizer = "mini-batch" 
    batch_size = 128
    epochs = 100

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

    mlp_model.fit(X_train, y_train, x_val=X_val, y_val=y_val)

    train_loss, train_acc = mlp_model.evaluate(X_train, y_train)
    val_loss, val_acc = mlp_model.evaluate(X_val, y_val)

    print(f"Training Loss: {train_loss}, Training Accuracy: {train_acc}")
    print(f"Validation Loss: {val_loss}, Validation Accuracy: {val_acc}")

    y_pred = mlp_model.predict(X_val)
    # print("Predictions:", y_pred)

    predicted_labels = mlb.inverse_transform(y_pred)
    # print("Predicted Labels:", predicted_labels)

    actual_labels = mlb.inverse_transform(y_val)
    # print("Actual Labels:", actual_labels)

    print("Accuracy:", mlp_model.calculate_accuracy(y_val, y_pred))

    def calculate_tp_fp_fn(y_true, y_pred):
        tp = np.sum(np.logical_and(y_true == 1, y_pred == 1), axis=0)
        fp = np.sum(np.logical_and(y_true == 0, y_pred == 1), axis=0)
        fn = np.sum(np.logical_and(y_true == 1, y_pred == 0), axis=0)
        return tp, fp, fn

    def calculate_metrics(y_true, y_pred):
        tp, fp, fn = calculate_tp_fp_fn(y_true, y_pred)

        total_tp = np.sum(tp)
        total_fp = np.sum(fp)
        total_fn = np.sum(fn)
        
        micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) != 0 else 0
        micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) != 0 else 0
        micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) != 0 else 0

        precision_per_class = tp / (tp + fp + 1e-8)
        recall_per_class = tp / (tp + fn + 1e-8)
        f1_per_class = (2 * precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + 1e-8)

        macro_precision = np.mean(precision_per_class)
        macro_recall = np.mean(recall_per_class)
        macro_f1 = np.mean(f1_per_class)

        return micro_precision, micro_recall, micro_f1, macro_precision, macro_recall, macro_f1

    def calculate_hamming_loss(y_true, y_pred):
        incorrect_labels = np.sum(np.not_equal(y_true, y_pred))
        total_labels = y_true.shape[0] * y_true.shape[1]
        return incorrect_labels / total_labels

    y_pred = mlp_model.predict(X_val)

    micro_precision, micro_recall, micro_f1, macro_precision, macro_recall, macro_f1 = calculate_metrics(y_val, y_pred)

    hamming_loss_value = calculate_hamming_loss(y_val, y_pred)

    print(f"Micro Precision: {micro_precision}")
    print(f"Micro Recall: {micro_recall}")
    print(f"Micro F1 Score: {micro_f1}")
    print(f"Macro Precision: {macro_precision}")
    print(f"Macro Recall: {macro_recall}")
    print(f"Macro F1 Score: {macro_f1}")
    print(f"Hamming Loss: {hamming_loss_value}")

# run_multi_label()