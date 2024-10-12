import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss
import sys

sys.path.append("../../")
from models.mlp.regression import MLP_regression
from models.knn.knn_vectorise import kNN
from performance_measures.knn_metrics import Metrics
from models.mlp.mlp import MLP

class AutoEncoder:
    def __init__(self, input_size, reduced_dim_number, hidden_layers, neurons_per_layer, learning_rate, activation_function, optimizer, batch_size, epochs):
        self.input_size = input_size
        self.reduced_dim_number = reduced_dim_number
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.learning_rate = learning_rate
        self.activation_function = activation_function
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.epochs = epochs

        self.autoencoder = MLP_regression(
            input_size=input_size,
            output_size=input_size,
            hidden_layers=hidden_layers,
            neurons_per_layer=neurons_per_layer,
            learning_rate=learning_rate,
            activation_function = activation_function,
            optimizer=optimizer,
            batch_size=batch_size,
            epochs=epochs,
        )

    def fit(self, x_train, x_val=None):
        self.autoencoder.fit(x_train, x_train)

    def get_latent(self, x):
        activations = self.autoencoder.get_activations(x)
        return activations[len(activations) // 2]

def custom_one_hot(y):
    unique_classes = np.unique(y)
    one_hot_encoded = np.zeros((len(y), len(unique_classes)))
    for i, label in enumerate(y):
        one_hot_encoded[i, unique_classes == label] = 1
    return one_hot_encoded

df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
df = df.dropna()
df = df.drop_duplicates(subset="track_name", keep="first")

for col in [
    "duration_ms",
    "popularity",
    "tempo",
    "loudness",
    "key",
    "time_signature",
]:
    df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

numerical_features = [
   "popularity",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "energy",
    "danceability",
    "duration_ms",
    "tempo",
]

X = df[numerical_features].values
y = df["track_genre"].values
# df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
# X = df.drop(columns=["quality", "Id"]).values
# y = df["quality"].values.reshape(-1, 1)

# y_one_hot = custom_one_hot(y)
# X_train, X_test, y_train, y_test = train_test_split(X, y_one_hot, test_size=0.2, random_state=42)
def reduce_dataset(run_mlp = False):
    input_size = X.shape[1]
    reduced_dim_number = 6
    neurons_per_layer = [6]
    hidden_layers = len(neurons_per_layer)
    learning_rate = 0.5
    activation_function = "relu"
    optimizer = "mini-batch"
    batch_size = 32
    epochs = 200

    autoencoder = AutoEncoder(
        input_size,
        reduced_dim_number,
        hidden_layers,
        neurons_per_layer,
        learning_rate,
        activation_function,
        optimizer,
        batch_size,
        epochs,
    )
    autoencoder.fit(X)
    latent_representation = autoencoder.get_latent(X)
    print("Latent Representation Shape:", latent_representation.shape)
    mse = np.mean((X - autoencoder.autoencoder.predict(X)) ** 2)
    print(f"Mean Squared Error: {mse}")

    knn = kNN(k=43, distance_metric="manhattan")

    # knn.split_data(latent_representation, y, train_ratio=0.8, val_ratio=0.1)
    knn.split_data(X, y, train_ratio=0.8, val_ratio=0.1)
    predictions, accuracy = knn.predict(is_test=True)
    print("Own KNN Class:")
    # for i in range(40):
    #     print(f"Predicted: {predictions[i]}, Actual: {knn.y_test[i]}")
    knn_metric = Metrics(knn.y_test, predictions, df["track_genre"].unique())
    knn_metric.compute_metrics()



    def spotify(y):
        y = custom_one_hot(y)
        x_train, x_test, y_train, y_test = train_test_split(latent_representation, y, test_size=0.2, random_state=42)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

        model = MLP(    
            input_size=x_train.shape[1],
            output_size=y_train.shape[1],
            hidden_layers=2,
            neurons_per_layer=[48, 16],
            learning_rate=0.1,
            activation_function="sigmoid",
            optimizer="mini-batch",
            batch_size=32,
            epochs=100,
        )
        model.fit(x_train, y_train, x_val, y_val)
        # model.fit(x_train, y_train)

        y_pred = model.predict(x_test)
        y_test_int = np.argmax(y_test, axis=1)
        # accuracy = accuracy_score(y_test_int, y_pred)
        # print(f"Accuracy: {accuracy}")
        print("MLP Class:")
        metrics = Metrics(y_test_int, y_pred, np.unique(y_test_int))
        metrics.compute_metrics()

    if run_mlp:
        spotify(y)

# reduce_dataset()
