import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from scipy.stats import multivariate_normal
from scipy.cluster.hierarchy import dendrogram, linkage
import os
import time

sys.path.append("./../../")

from models.kmc.kmc import *
from models.gmm.gmm import *
from models.pca.pca import *
from models.knn.knn_vectorise import kNN
from performance_measures.knn_metrics import Metrics
from models.heirarchial.heirarchial import *


print("Enter 1 for KMC")
print("Enter 2 for GMM")
print("Enter 3 for PCA")
print("Enter 4 for PCA + Clustering")
print("Enter 5 for Heirarchial")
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
        # "time_signature",
        # "key",
        # "mode"
    ]

    x = np.column_stack([df[feature].values for feature in numerical_features])
    y = df["track_genre"].values

    reduced_data, selected_feature_idx = scree_plot(x, y)
    # print(selected_feature_idx)

    selected_feature_names = [numerical_features[i] for i in selected_feature_idx]
    # print(selected_feature_names)


    start_time = time.time()
    knn_1 = kNN(k=43, distance_metric="manhattan")

    knn_1.split_data(x, y, train_ratio=0.8, val_ratio=0.1)
    predictions_1, accuracy_1 = knn_1.predict(is_test=True)

    knn_metric_1 = Metrics(knn_1.y_test, predictions_1, df["track_genre"].unique())
    knn_metric_1.compute_metrics()

    time_taken_1 = time.time() - start_time

    print("Time taken for complete dataset: ", time_taken_1)

    start_time = time.time()

    knn = kNN(k=43, distance_metric="manhattan")
    
    # Use reduced_data and original 'y' labels for kNN
    knn.split_data(reduced_data, y, train_ratio=0.8, val_ratio=0.1)

    predictions, accuracy = knn.predict(is_test=True)

    knn_metric = Metrics(knn.y_test, predictions, df["track_genre"].unique())
    knn_metric.compute_metrics()

    time_taken = time.time() - start_time

    print("Time taken for reduced dataset: ", time_taken)


    # plt.bar(["Complete Dataset", "Reduced Dataset"], [time_taken_1, time_taken])
    # plt.savefig("../../assignments/2/figures/knn_inference_time.png")
    # plt.show()

    # plot 


k2 = 4
kmeans3 = 8
kgmm3 = 5
kgmm1 = 2

if choice == 1:
    run_KMC(6, x, y)
    elbow_method(x, y)
elif choice == 2:
    run_GMM(kgmm1, x, y)
    run_sklearn_GMM(x, y)
elif choice == 3:
    run_PCA(x, y)
    run_sklearn_PCA(x, y)
elif choice == 4:
    # print(reduced_data.shape)
    run_KMC(k2, x, y)
    reduced_data, _ = scree_plot(x, y)
    elbow_method(reduced_data, y)
    run_KMC(kmeans3, reduced_data, y)
    print(reduced_data.shape)
    run_GMM(k2, x, y)
    run_GMM(kgmm3, reduced_data, y)
    # run_sklearn_GMM(reduced_data, y)
    # print(reduced_data.shape)
elif choice == 5:
    run_heirarchial()
elif choice == 6:
    run_kNN()
