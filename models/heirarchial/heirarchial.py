from scipy.cluster.hierarchy import linkage, dendrogram
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def get_linkage(x):
    linkage_matrix = linkage(x, metric='euclidean', method='ward')
    return linkage_matrix

def plot_dendrogram(linkage_matrix):
    dendrogram(linkage_matrix)
    plt.show()

def run_heirarchial():
    df = pd.read_csv("../../data/data.csv")
    x = df[['x', 'y']].values
    y = df['color'].values

    linkage_matrix = get_linkage(x)
    print(linkage_matrix)
    plot_dendrogram(linkage_matrix)

run_heirarchial()