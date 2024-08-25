import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import sys

sys.path.append("./../../")

from models.knn.knn_vectorise import kNN
from performance_measures.knn_metrics import Metrics


def hyperparameter_tuning():
    k_distance_accuracy = {}
    # for k in [1,3,5,10,15,20,25,30,35,40]:
    for k in [1,3,5,10,15,20,25,30,35,40,50,70,100]:
        for distance_metric in ["euclidean", "manhattan", "cosine"]:
            knn = kNN(k=k, distance_metric=distance_metric, features=["popularity", "loudness", "speechiness", "acousticness","instrumentalness", "liveness", "valence", 
"energy", "danceability","duration_ms", "tempo", "time_signature"])
            knn.split_data(df, 0.8, 0.1)
            predictions, acc = knn.predict(0)
            # knn_metric = Metrics(knn.y_test, predictions, df["track_genre"].unique())
            # knn_metric.compute_metrics()
            k_distance_accuracy[(k, distance_metric)] = acc
    # print(k_distance_accuracy)
    return k_distance_accuracy


def plot_k_distance_accuracy(k_distance_accuracy):
    # Extract unique k values and distance metrics
    k_values = sorted(list(set([k for k, _ in k_distance_accuracy.keys()])))
    distance_metrics = sorted(list(set([metric for _, metric in k_distance_accuracy.keys()])))
    
    # Prepare data for plotting
    accuracy_data = {metric: [] for metric in distance_metrics}
    
    for k in k_values:
        for metric in distance_metrics:
            accuracy_data[metric].append(k_distance_accuracy[(k, metric)])
    
    # Define the position of bars
    bar_width = 0.2  # Width of each bar
    index = np.arange(len(k_values))  # Base index for the bars

    # Plotting the bars
    fig, ax = plt.subplots()

    # Create bars for each distance metric
    for i, metric in enumerate(distance_metrics):
        ax.bar(index + i * bar_width, accuracy_data[metric], bar_width, label=metric)

    # Add labels, title, and custom x-axis tick labels, etc.
    ax.set_xlabel('k Value')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy by k Value and Distance Metric')
    ax.set_xticks(index + bar_width)  # Center the tick labels
    ax.set_xticklabels(k_values)
    ax.legend()

    # Display the plot
    # plt.show()
    plt.savefig("./k_distance_accuracy.png")
    

start = time.time()

df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
df = df.drop_duplicates(subset='track_name', keep='first')

for col in ["duration_ms", "popularity", "tempo", "loudness", "key", "time_signature"]:
    df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
    # df[col] = (df[col] - df[col].mean()) / df[col].std()


# k_distance_accuracy = hyperparameter_tuning()

# sorted_k_distance_accuracy = dict(sorted(k_distance_accuracy.items(), key=lambda item: item[1], reverse=True))
# print(sorted_k_distance_accuracy[:10])

# plot_k_distance_accuracy(sorted_k_distance_accuracy)

knn = kNN(k=40, distance_metric="manhattan", features=["popularity", "loudness", "speechiness", "acousticness","instrumentalness", "liveness", "valence", 
"energy", "danceability","duration_ms", "tempo", "time_signature"])
knn.split_data(df, 0.8, 0.1)
predictions, _ = knn.predict(1)
# print(knn.y_test)   
knn_metric = Metrics(knn.y_test, predictions, df["track_genre"].unique())
knn_metric.compute_metrics()


print(f"Time taken: {time.time() - start} seconds")
