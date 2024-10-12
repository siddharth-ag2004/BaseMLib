import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, log_loss
import sys

sys.path.append("../../")
from models.mlp.mlp import MLP, normal_classification, sweep
from models.mlp.multi_label_mlp import MLP_MultiLabel, run_multi_label
from models.mlp.regression import MLP_regression, normal,logistic_regression
from models.knn.knn_vectorise import kNN
from performance_measures.knn_metrics import Metrics
from models.mlp.autoencoder import AutoEncoder, reduce_dataset

def preprocess(choice):
    if(choice == 1):
        df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
        pd.set_option('display.max_columns', None)
        print(df.describe())
        pd.reset_option('display.max_columns')

        fig, axs = plt.subplots(5, 3, figsize=(12, 8))
        fig.suptitle('Distribution of Wine Dataset Features', fontsize=16)

        features = df.columns
        features = features[:-1]
        # print(features)

        axs = axs.ravel()
        for i, feature in enumerate(features):
            axs[i].hist(df[feature], bins=30, edgecolor='black', alpha=0.7)
            axs[i].set_title(feature)

        for i in range(len(features), len(axs)):
            axs[i].axis('off')

        plt.tight_layout(rect=[0, 0, 1, 0.95], pad=2.0)
        plt.savefig("./figures//dataset_distribution_wine.png")
        plt.show()
        x_train, x_val, y_train, y_val = train_test_split(df[features], df["quality"], test_size=0.2, random_state=42)
        # scaler = StandardScaler()
        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])
    
    else:
        df = pd.read_csv("../../data/HousingData.csv", engine="pyarrow")

        pd.set_option('display.max_columns', None)
        print(df.describe())
        pd.reset_option('display.max_columns')

        fig, axs = plt.subplots(5, 3, figsize=(12, 8))
        fig.suptitle('Distribution of Housing Data Features', fontsize=16)
        features = df.columns
        x_train, x_val, y_train, y_val = train_test_split(df[features], df["MEDV"], test_size=0.2, random_state=42)
        # features = features[:-1]
        # print(features)

        axs = axs.ravel()
        for i, feature in enumerate(features):
            axs[i].hist(df[feature], bins=30, edgecolor='black', alpha=0.7)
            axs[i].set_title(feature)

        for i in range(len(features), len(axs)):
            axs[i].axis('off')

        plt.tight_layout(rect=[0, 0, 1, 0.95], pad=2.0)
        plt.savefig("./figures//dataset_distribution_housing.png")
        plt.show()

        # scaler = StandardScaler()
        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])





print("Enter 0 for preprocessing of Wine Dataset Features")
print("Enter 1 for MLP classification")
print("Enter 2 for MLP multi-label classification")
print("Enter 3 for preprocessing of Housing Data Features")
print("Enter 4 for MLP regression")
print("Enter 5 for logistic regression")
print("Enter 6 for Autoencoder and KNN on spotify data")
print("Enter 7 for Autoencoder and MLP classification on spotify data")
print("Enter 8 for sweep in mlp classification")
print("Enter 9 for sweep in mlp regression")

choice = int(input())

if choice == 0:
    preprocess(1)
elif choice == 1:
    normal_classification()
elif choice == 2:
    run_multi_label()
elif choice == 3:
    preprocess(2)
elif choice == 4:
    normal()
elif choice == 5:
    logistic_regression()
elif choice == 6:
    reduce_dataset()
elif choice == 7:
    reduce_dataset(run_mlp=True)
elif choice == 8:
    sweep()
elif choice == 9:
    normal(is_sweep=True)