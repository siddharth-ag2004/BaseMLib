import wandb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import sys

sys.path.append("../..")
from models.mlp.mlp import MLP

# Initialize W&B project
wandb.init(project="mlp_wine_quality", entity="s1d")

# Load dataset
df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
x = df.drop(columns=["quality", "Id"]).values
y = df["quality"].values.reshape(-1, 1)

# Custom one-hot encoding function
def custom_one_hot(y):
    unique_classes = np.unique(y)
    one_hot_encoded = np.zeros((len(y), len(unique_classes)))
    for i, label in enumerate(y):
        one_hot_encoded[i, unique_classes == label] = 1
    return one_hot_encoded

y_one_hot = custom_one_hot(y)

# Train-test split (Test set: 20%)
x_train, x_test, y_train, y_test = train_test_split(x, y_one_hot, test_size=0.2, random_state=42)

# Split validation data (20% of training data)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)

# Define the MLP model
mlp = MLP(
    input_size=x_train.shape[1],
    output_size=y_train.shape[1],
    hidden_layers=2,
    neurons_per_layer=[64, 64],
    learning_rate=0.01,
    activation_function="sigmoid",
    optimizer="mini-batch",
    batch_size=32,
    epochs=100,
)

# Train the model with validation data and log metrics during training
mlp.fit(x_train, y_train, x_val, y_val)

# Predict on test data
y_pred = mlp.predict(x_test)

# Get predicted classes (argmax to get class indices)
y_pred_class = np.argmax(y_pred, axis=1)

# Get true labels (argmax on one-hot encoded y_test)
y_test_class = np.argmax(y_test, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_test_class, y_pred_class)
print(f"Accuracy: {accuracy}")
print(f"Predicted classes: {y_pred_class}")
print(f"Actual classes: {y_test_class}")

# Log final accuracy to W&B
wandb.log({"test_accuracy": accuracy})
wandb.finish()
