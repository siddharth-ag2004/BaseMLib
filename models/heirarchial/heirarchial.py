from scipy.cluster.hierarchy import linkage, dendrogram
import pandas as pd
import matplotlib.pyplot as plt

def get_linkage(x, method, metric):
    linkage_matrix = linkage(x, method=method, metric=metric)
    return linkage_matrix

def plot_dendogram(linkage_matrix, method, metric):
    plt.figure(figsize=(10, 7))
    plt.title(f'Dendrogram using {method} linkage with {metric} metric')
    dendrogram(linkage_matrix)
    plt.xlabel('Samples')
    plt.ylabel('Distance')
    plt.savefig(f"../../assignments/2/figures/dendrogram_{method}_{metric}.png")
    plt.show()

def matrix_linkage_method(x):
    methods = ['single', 'complete', 'average', 'centroid', 'ward', 'median']
    metrics = ['euclidean', 'cosine', 'minkowski']

    for method in methods:
        if method in ['centroid', 'ward', 'median']:
            linkage_matrix = get_linkage(x, method, 'euclidean')
            if(method == 'ward'):
                print(linkage_matrix)
            plot_dendogram(linkage_matrix, method, 'euclidean')
        else:
            for metric in metrics:
                linkage_matrix = get_linkage(x, method, metric)
                plot_dendogram(linkage_matrix, method, metric)

def run_heirarchial():
    df = pd.read_csv("../../data/data.csv")
    x = df[['x', 'y']].values
    matrix_linkage_method(x)

# run_heirarchial()
