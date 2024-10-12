import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import wandb
import sys

sys.path.append("../../")
# from models.mlp.mlp import MLP


class MLP_regression:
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
        logistic_regression=False,
        loss_function="mse" 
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
        self.patience = 100
        self.best_val_loss = np.inf
        self.no_improvement_count = 0
        self.logistic_regression = logistic_regression
        self.loss_function = loss_function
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

    def initialize_weights(self, input_dim, output_dim):
        return np.random.uniform(-0.1, 0.1, (input_dim, output_dim))

    def initialize_biases(self, output_dim):
        return np.zeros((output_dim,))

    def assign_params(self):
        if(self.hidden_layers > 0):
            self.weights.append(self.initialize_weights(self.input_size, self.neurons_per_layer[0]))
            self.biases.append(self.initialize_biases(self.neurons_per_layer[0]))
            for i in range(1, len(self.neurons_per_layer)):
                self.weights.append(self.initialize_weights(self.neurons_per_layer[i - 1], self.neurons_per_layer[i]))
                self.biases.append(self.initialize_biases(self.neurons_per_layer[i]))
            
            self.weights.append(self.initialize_weights(self.neurons_per_layer[-1], self.output_size))
            self.biases.append(self.initialize_biases(self.output_size))
        else:
            self.weights.append(self.initialize_weights(self.input_size, self.output_size))
            self.biases.append(self.initialize_biases(self.output_size))

    def forward_propagation(self, x):
        activations = [x]
        # print(f"Activations: {activations}")
        if(self.logistic_regression == False):
            for layer in range(len(self.neurons_per_layer)):
                z = np.dot(activations[-1], self.weights[layer]) + self.biases[layer]
                a = self.activation(z)
                activations.append(a)
        
        # if self.hidden_layers > 0:
        z = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]

        if self.logistic_regression == True:
            output = self.sigmoid(z)
        else:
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
        if self.logistic_regression == True:
            if self.loss_function == "mse":
                return np.mean((y_true - y_pred) ** 2)
            elif self.loss_function == "bce":
                epsilon = 1e-12 
                y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
                return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        else:
            return np.mean((y_true - y_pred) ** 2)

    def fit(self, x_train, y_train, x_val=None, y_val=None):
        if x_val is not None and y_val is not None:
            wandb.init(project="mlp_regression", name="MLP_training_run")
        train_losses = []
        val_losses = []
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
            train_losses.append(train_loss)
            if x_val is not None and y_val is not None:
                val_loss = self.evaluate(x_val, y_val)
                val_losses.append(val_loss)
                if(val_loss < 1e5):
                    val_mse = val_loss
                    val_rmse = np.sqrt(val_mse)
                    val_r2 = 1 - (val_mse / np.var(y_val))
                    wandb.log({"Epoch": epoch+1, "Train Loss": train_loss, "val_loss": val_loss, "val_rmse": val_rmse, "val_r2": val_r2})
                    # wandb.log({"Epoch": epoch+1, "Train Loss": train_loss, "val_loss": val_loss})
                if val_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = val_loss
                    self.no_improvement_count = 0
                else:
                    self.no_improvement_count += 1

                if self.no_improvement_count >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    self.early_stop = True
                    break
        if self.logistic_regression == True:
            return train_losses, val_losses

    def get_activations(self, x):
        return self.forward_propagation(x)

    def evaluate(self, x, y):
        y_pred = self.forward_propagation(x)[-1]
        loss = self.compute_loss(y, y_pred)
        return loss

    def predict(self, x, threshold=0.5):
        y_pred = self.forward_propagation(x)[-1]
        if self.logistic_regression == True:
            return (y_pred >= threshold).astype(int)
        return y_pred
    
    def gradient_check(self, x, y, epsilon=1e-7, tolerance=1e-3):
        del_weights, del_biases = self.backpropagation(x, y)

        num_grad_weights = [np.zeros_like(w) for w in self.weights]
        num_grad_biases = [np.zeros_like(b) for b in self.biases]

        for layer in range(len(self.weights)):
            for i in range(self.weights[layer].shape[0]):
                for j in range(self.weights[layer].shape[1]):
                    self.weights[layer][i, j] += epsilon
                    plus_loss = self.compute_loss(self.forward_propagation(x)[-1], y)

                    self.weights[layer][i, j] -= 2 * epsilon
                    minus_loss = self.compute_loss(self.forward_propagation(x)[-1], y)

                    self.weights[layer][i, j] += epsilon

                    num_grad_weights[layer][i, j] = (plus_loss - minus_loss) / (2 * epsilon)

        for layer in range(len(self.biases)):
            for i in range(self.biases[layer].shape[0]):
                self.biases[layer][i] += epsilon
                plus_loss = self.compute_loss(self.forward_propagation(x)[-1], y)

                self.biases[layer][i] -= 2 * epsilon
                minus_loss = self.compute_loss(self.forward_propagation(x)[-1], y)

                self.biases[layer][i] += epsilon

                num_grad_biases[layer][i] = (plus_loss - minus_loss) / (2 * epsilon)


        scale = del_weights[0][0][0]/(num_grad_weights[0][0][0]+1e-8)
        for layer in range(len(self.weights)):
            num_grad_weights[layer] = num_grad_weights[layer] * scale
            num_grad_biases[layer] = num_grad_biases[layer] * scale


        for layer in range(len(self.weights)):
            weight_diff = np.linalg.norm(del_weights[layer] - num_grad_weights[layer]) / (np.linalg.norm(del_weights[layer]) + np.linalg.norm(num_grad_weights[layer]))
            bias_diff = np.linalg.norm(del_biases[layer] - num_grad_biases[layer]) / (np.linalg.norm(del_biases[layer]) + np.linalg.norm(num_grad_biases[layer]))

            if weight_diff > tolerance:
                print(f"Weight gradient check failed for layer {layer}. Difference: {weight_diff}")
                return False

            if bias_diff > tolerance:
                print(f"Bias gradient check failed for layer {layer}. Difference: {bias_diff}")
                return False
            
        print("Gradient check passed!")
        return True

def handle_missing_data(df):
    imputer = SimpleImputer(strategy="mean")
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    return df_imputed


def logistic_regression():
    df = pd.read_csv("../../data/diabetes.csv")
    df = handle_missing_data(df)
    x = df.drop(columns=["Outcome"]).values
    y = df["Outcome"].values.reshape(-1, 1)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    x_val = scaler.transform(x_val)

    mlp_mse = MLP_regression(
        input_size=x_train.shape[1],
        output_size=1,
        hidden_layers=0,
        neurons_per_layer=[],  
        learning_rate=0.1,
        activation_function="relu",
        optimizer="mini-batch",
        batch_size=32,
        epochs=500,
        loss_function="mse",
        logistic_regression=True
    )
    mse_train_losses, mse_val_losses = mlp_mse.fit(x_train, y_train, x_val, y_val)

    mlp_bce = MLP_regression(
        input_size=x_train.shape[1],
        output_size=1,
        hidden_layers=0,
        neurons_per_layer=[], 
        learning_rate=0.1,
        activation_function="relu",
        optimizer="mini-batch",
        batch_size=32,
        epochs=400,
        logistic_regression=True,
        loss_function="bce"
    )
    bce_train_losses, bce_val_losses = mlp_bce.fit(x_train, y_train, x_val, y_val)

    def plot_losses(train_losses, val_losses, loss_type):
        plt.figure(figsize=(12, 6))
        plt.plot(train_losses, label=f"{loss_type} Train Loss")
        plt.plot(val_losses, label=f"{loss_type} Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        # plt.xticks(np.arange(0, len(train_losses), step=10))
        plt.legend()
        plt.title(f"Loss vs. Epochs ({loss_type})")
        plt.savefig(f"../../assignments/3/figures/logistic_regression_{loss_type}.png")
        plt.show()
    
    plot_losses(mse_train_losses, mse_val_losses, "MSE")
    plot_losses(bce_train_losses, bce_val_losses, "BCE")
    print(f"MSE Train Loss: {mse_train_losses[-1]}")
    print(f"MSE Validation Loss: {mse_val_losses[-1]}")
    print(f"BCE Train Loss: {bce_train_losses[-1]}")
    print(f"BCE Validation Loss: {bce_val_losses[-1]}")

    y_pred_mse = mlp_mse.predict(x_test)
    y_pred_bce = mlp_bce.predict(x_test, threshold=0.5)
    y_test = y_test.reshape(-1)
    y_pred_mse = y_pred_mse.reshape(-1)
    y_pred_bce = y_pred_bce.reshape(-1)
    mse_accuracy = np.mean(y_test == y_pred_mse)
    bce_accuracy = np.mean(y_test == y_pred_bce)
    print(f"MSE Accuracy: {mse_accuracy}")
    print(f"BCE Accuracy: {bce_accuracy}")


# wandb.login() 
sweep_config = {
    "method": "grid",
    "metric": {"name": "val_loss", "goal": "minimize"},
    "parameters": {
        "learning_rate": {"values": [0.01, 0.1]},
        "activation_function": {"values": ["sigmoid","relu", "tanh"]},
        "optimizer": {"values": ["batch", "mini-batch", "SGD"]},
        "neurons_per_layer": {"values": [[48, 16], [64, 32]]},
        "batch_size": {"values": [32, 128]},
    }
}

def normal(is_sweep=False):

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
    if is_sweep == False:
        # wandb.init(project="mlp_regression", name="MLP_training_run")
        mlp = MLP_regression(
            input_size=x_train.shape[1],
            output_size=1, 
            hidden_layers=2,
            neurons_per_layer=[64, 32],
            learning_rate=0.01,
            activation_function="relu",
            optimizer="batch", 
            batch_size=32, 
            epochs=1000,
        )

        mlp.fit(x_train, y_train, x_val, y_val)

        y_pred = mlp.predict(x_test)

        mse = np.mean((y_test - y_pred) ** 2)
        print(f"Mean Squared Error: {mse}")

        mae = np.mean(np.abs(y_test - y_pred))
        print(f"Mean Absolute Error: {mae}")

        rmse = np.sqrt(mse)
        print(f"Root Mean Squared Error: {rmse}")

        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        print(f"R-squared: {r2}")

        mlp.gradient_check(x_train[0].reshape(1, -1), y_train[0].reshape(1, -1))

        plt.figure(figsize=(12, 6))
        plt.scatter(range(len(y_test)), y_test, label="True Values")
        plt.scatter(range(len(y_pred)), y_pred, label="Predicted Values")
        plt.xlabel("Data Points")
        plt.ylabel("MEDV")
        plt.legend()
        plt.title("True vs. Predicted Values")
        plt.savefig("../../assignments/3/figures/regression_true_vs_pred.png")
        plt.show()


    if is_sweep:
        def sweep():
            sweep_id = wandb.sweep(sweep_config, project="mlp_regression")

            def sweep_train(config=None):
                with wandb.init(config=config):
                    config = wandb.config
                    mlp = MLP_regression(
                        input_size=x_train.shape[1],
                        output_size=1, 
                        hidden_layers=2,
                        neurons_per_layer=config.neurons_per_layer,
                        learning_rate=config.learning_rate,
                        activation_function=config.activation_function, 
                        optimizer=config.optimizer, 
                        batch_size=config.batch_size, 
                        epochs=400,

                    )
                mlp.fit(x_train, y_train, x_val, y_val)
            wandb.agent(sweep_id, function=sweep_train)

        sweep()

# logistic_regression()
# normal(is_sweep=True)
# normal()