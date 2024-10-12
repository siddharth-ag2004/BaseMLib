import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def preprocess(choice):
    if(choice == 1):
        df = pd.read_csv("../../data/WineQT.csv", engine="pyarrow")
        pd.set_option('display.max_columns', None)
        print(df.describe())
        # pd.reset_option('display.max_columns')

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

        # scaler = StandardScaler()
        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])
    
    else:
        df = pd.read_csv("../../data/HousingData.csv", engine="pyarrow")

        print(df.describe())

        fig, axs = plt.subplots(5, 3, figsize=(12, 8))
        fig.suptitle('Distribution of Housing Data Features', fontsize=16)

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
        plt.savefig("./figures//dataset_distribution_housing.png")
        plt.show()

        # scaler = StandardScaler()
        scaler = MinMaxScaler()
        df[features] = scaler.fit_transform(df[features])


# preprocess(2)
