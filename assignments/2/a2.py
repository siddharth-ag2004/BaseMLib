import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from scipy.stats import multivariate_normal
from scipy.cluster.hierarchy import dendrogram, linkage
import os

sys.path.append("./../../")

from models.kmc.kmc import *
from models.gmm.gmm import *
from models.pca.pca import *
from models.knn.knn_vectorise import kNN
from performance_measures.knn_metrics import Metrics


print("Enter 1 for KMC")
print("Enter 2 for GMM")
print("Enter 3 for PCA")
print("Enter 4 for PCA + Clustering")
print("Enter 6 for PCA + kNN")

choice = int(input())

df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
df["vit"] = df["vit"].apply(np.array)

x = np.vstack(df["vit"].values)
y = df["words"].values

# df = pd.read_csv("../../data/data.csv")
# x = df[['x', 'y']].values
# y = df['color'].values


def run_kNN():
    df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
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

    # x = df.drop(columns=["track_genre","track_id","artists","album_name","track_name"]).values
    # x = df[["popularity", "loudness", "speechiness", "acousticness","instrumentalness", "liveness", "valence"]]
    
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
        "time_signature",
        "key",
        "mode"
    ]

    x = np.column_stack([df[feature].values for feature in numerical_features])
    y = df["track_genre"].values

    reduced_data, selected_feature_idx = scree_plot(x, y)
    print(selected_feature_idx)

    # Convert numpy array to list of indices
    selected_feature_idx_list = selected_feature_idx.tolist()

    # Use the list of indices to get feature names
    selected_feature_names = [numerical_features[i] for i in selected_feature_idx_list]

    print(selected_feature_names)
    knn = kNN(k=40, distance_metric="manhattan", features=selected_feature_names)
    # print(x.shape)
    # print(reduced_data.shape)
    # print(reduced_data[0])
    # print(x[0])
    # print(reduced_data[0])
    knn.split_data(df, 0.8, 0.1)
    predictions, _ = knn.predict(1)
    knn_metric = Metrics(knn.y_test, predictions, df["track_genre"].unique())
    knn_metric.compute_metrics()


k2 = 4

if choice == 1:
    run_KMC(3, x, y)
    elbow_method(x, y)
elif choice == 2:
    run_GMM(x, y)
    run_sklearn_GMM(3, x, y)
elif choice == 3:
    run_PCA(x, y)
    run_sklearn_PCA(x, y)
elif choice == 4:
    # print(reduced_data.shape)
    run_KMC(k2, x, y)
    reduced_data, _ = scree_plot(x, y)
    elbow_method(reduced_data, y)
    run_KMC(9, reduced_data, y)
    print(reduced_data.shape)
    run_GMM(k2, reduced_data, y)
    # print(reduced_data.shape)
elif choice == 6:
    run_kNN()
