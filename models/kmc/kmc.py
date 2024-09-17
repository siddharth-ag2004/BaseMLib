import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class KMC:

    def __init__(self, k, x, y):
        self.x = x
        # print(self.x.shape)
        self.y = y
        self.k = k

    def assign_centers(self, k):
        centers_idx = np.random.choice(self.x.shape[0], k, replace=False)
        # centers_idx = np.arange(k)
        # print(centers_idx)
        self.centers = self.x[centers_idx]
        # self.centers_idx = centers_idx

    def distance(self, points, centers):
        return np.linalg.norm(points[:, np.newaxis] - centers, axis=2)

    def fit(self):
        self.assign_centers(self.k)

    def predict(self):
        while True:
            distances = self.distance(self.x, self.centers)
            # print(distances)
            cluster_assignments = np.argmin(distances, axis=1)
            cluster_distances = np.min(distances, axis=1)
            # print(cluster_distances)
            new_centers = np.zeros_like(self.centers)

            for i in range(self.k):
                points_in_cluster = self.x[cluster_assignments == i]
                new_centers[i] = points_in_cluster.mean(axis=0)
            
            if np.array_equal(new_centers, self.centers):
                break

            self.centers = new_centers
        self.cluster_assignments = cluster_assignments  
        self.cluster_distances = cluster_distances

        return cluster_assignments
    
    def get_cost(self):
        return np.sum(self.cluster_distances ** 2)  
        
            
def run_KMC(k, x, y):
    # df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    # df['vit'] = df['vit'].apply(np.array)

    # x = np.vstack(df['vit'].values)
    # y = df['words'].values

    # df = pd.read_csv("../../data/data.csv")

    # x = df[['x', 'y']].values
    # y = df['color'].values

    kmc = KMC(k, x, y)
    kmc.fit()

    cluster_assignments = kmc.predict()

    # Output the results
    print("Final cluster assignments:", cluster_assignments)
    print(len(cluster_assignments))
        
    print("Final centers:", kmc.centers)

    # print(df['words'][cluster_assignments == 0].values)
    # print(df['words'][cluster_assignments == 1].values)
    # print(df['words'][cluster_assignments == 2].values)
    # print(df['words'][cluster_assignments == 3].values)
    # for i in range(8):
    #     print(df['words'][cluster_assignments == i].values)

    # print all clusters
    for i in range(k):
        print(y[cluster_assignments == i])

    print("Cost:", kmc.get_cost())


    plt.figure(figsize=(10, 8))
    plt.scatter(x[:, 0], x[:, 1], c=cluster_assignments)
    plt.colorbar(label='Cluster')
    plt.xlabel('first feature')
    plt.ylabel('second feature')
    plt.title('KMC Clustering')
    # plt.show()
    # plt.savefig("../../assignments/2/figures/kmeans3_words.png")
    plt.show()

def elbow_method(x, y):
    # df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    # df['vit'] = df['vit'].apply(np.array)

    # x = np.vstack(df['vit'].values)
    # y = df['words'].values
    # df = pd.read_csv("../../data/data.csv")
    # x = df[['x', 'y']].values
    # y = df['color'].values

    wcss = []
    for k in range(1, 21):
        kmc = KMC(k, x, y)
        kmc.fit()
        cluster_assignments = kmc.predict()
        wcss.append(kmc.get_cost())

    plt.plot(range(1, 21), wcss, marker='o')
    plt.xlabel('Number of clusters')
    plt.ylabel('WCSS')
    plt.title('Elbow Method for Optimal k')
    # plt.savefig("../../assignments/2/figures/kmc_pca_elbow.png")
    plt.show()