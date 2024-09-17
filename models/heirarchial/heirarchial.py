import scipy.cluster.hierarchy as hc
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def get_linkage(x, method, metric):
    linkage_matrix = hc.linkage(x, method=method, metric=metric)
    return linkage_matrix

def plot_dendogram(linkage_matrix, method, metric):
    plt.figure(figsize=(10, 7))
    plt.title(f'Dendrogram using {method} linkage with {metric} metric')
    _ = hc.dendrogram(linkage_matrix)
    plt.xlabel('Samples')
    plt.ylabel('Distance')
    plt.tight_layout()
    # plt.savefig(f"../../assignments/2/figures/dendrogram_{method}_{metric}.png")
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

def create_and_print_clusters(linkage_matrix, k, words):
    clusters = hc.fcluster(linkage_matrix, t=k, criterion='maxclust')
    
    print(f'Clusters for k={k}:')
    unique_clusters = np.unique(clusters)
    cluster_words = {cluster: [] for cluster in unique_clusters}
    
    for index, cluster in enumerate(clusters):
        cluster_words[cluster].append(words[index])
    
    for cluster, words_list in cluster_words.items():
        print(f'Cluster {cluster}:')
        print(f'  Words: {words_list}')
        print(f'  Number of samples: {len(words_list)}')
    print()

def run_heirarchial():
    # df = pd.read_csv("../../data/data.csv")
    # x = df[['x', 'y']].values
    df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    df["vit"] = df["vit"].apply(np.array)

    x = np.vstack(df["vit"].values)
    y = df["words"].values
    matrix_linkage_method(x)
    linkage_matrix = get_linkage(x, 'ward', 'euclidean')
    k_best1 = 6
    k_best2 = 5
    create_and_print_clusters(linkage_matrix, k_best1, y)
    # create_and_print_clusters(linkage_matrix, k_best2, y)

# run_heirarchial()