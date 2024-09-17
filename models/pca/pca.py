import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class PCA:
    def __init__(self, n_components, x, y):
        self.n_components = n_components
        self.x = x
        self.y = y

    def centre_data(self):
        self.centre_data = self.x - np.mean(self.x, axis=0)
        # return self.centre_data

    def covariance_matrix(self, x):
        self.covariance_matrix = np.cov(x, rowvar=False)
        # return self.covariance_matrix
    
    def eigen_decomposition(self):
        self.eigen_values, self.eigen_vectors = np.linalg.eig(self.covariance_matrix)
        self.eigen_values = np.real(self.eigen_values)
        self.eigen_vectors = np.real(self.eigen_vectors)
        # return  self.eigen_values, self.eigen_vectors

    def sort_eigen(self):
        idx = self.eigen_values.argsort()[::-1]
        self.eigen_values = self.eigen_values[idx]
        self.eigen_vectors = self.eigen_vectors[:, idx]
        # return self.eigen_values, self.eigen_vectors

    def fit(self):
        self.centre_data()
        self.covariance_matrix(self.centre_data)
        self.eigen_decomposition()
        self.sort_eigen()
        self.principal_components = self.eigen_vectors[:, :self.n_components]
        # return self.principal_components


    def transform(self):
        self.transformed_data = np.dot(self.centre_data, self.principal_components)
        # return self.transformed_data

    def checkPCA(self):
        inverse_transformed_data = np.dot(self.transformed_data, self.principal_components.T)
        inverse_transformed_data += np.mean(self.x, axis=0)
        return np.all(np.abs(self.x - inverse_transformed_data) < 2)

    
    def get_selected_feature_indices(self):

        abs_eigen_vectors = np.abs(self.principal_components)
        feature_importance = np.sum(abs_eigen_vectors, axis=1)
        sorted_indices = np.argsort(-feature_importance)  # Sort in descending order
        return sorted_indices[:self.n_components]


def run_PCA(x, y):
    # df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    # df['vit'] = df['vit'].apply(np.array)

    # x = np.vstack(df['vit'].values)
    # y = df['words'].values

    pca = PCA(2, x, y)
    pca.fit()
    pca.transform()
    # pca.checkPCA()
    # print(pca.transformed_data)
    print(pca.checkPCA())

    plt.scatter(pca.transformed_data[:, 0], pca.transformed_data[:, 1])
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('2D PCA Plot')
    # plt.savefig("../../assignments/2/figures/pca_2d.png")
    plt.show()

    # print("FROM 3D PLOT DATA BE ROUGHLY DIVIDED INTO 4 CLUSTERS")

    pca_3d = PCA(3, x, y)
    pca_3d.fit()
    pca_3d.transform()
    # print(pca_3d.transformed_data)
    # print(y)
    print(pca_3d.checkPCA())

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Use distinct colors for points
    colors = np.random.rand(pca_3d.transformed_data.shape[0])

    # Increase marker size for better visibility
    ax.scatter(pca_3d.transformed_data[:, 0], 
               pca_3d.transformed_data[:, 1], 
               pca_3d.transformed_data[:, 2], 
               c=colors, s=50, cmap='viridis')

    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_zlabel('Principal Component 3')
    ax.set_title('3D PCA Plot')

    # Set a good initial viewing angle
    ax.view_init(elev=30, azim=120)
    # plt.savefig("../../assignments/2/figures/pca_3d.png")
    plt.show()

def run_sklearn_PCA(x, y):
    from sklearn.decomposition import PCA
    pca = PCA(2)
    pca.fit(x)
    x_transformed = pca.transform(x)
    plt.scatter(x_transformed[:, 0], x_transformed[:, 1])
    plt.show()

def scree_plot(x, y):

    pca = PCA(107, x, y)
    pca.fit()
    pca.transform()

    cumulative_variance = np.cumsum(pca.eigen_values) / np.sum(pca.eigen_values)

    intersection_index = np.argmax(cumulative_variance >= 0.9) + 1  # +1 to match principal component numbers
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(pca.eigen_values) + 1), cumulative_variance, label='Cumulative Explained Variance')
    plt.axhline(y=0.9, color='r', linestyle='--', label='90% Variance Threshold')

    plt.scatter(intersection_index, cumulative_variance[intersection_index - 1], color='g', s=100, edgecolor='black', label=f'Intersection at PC {intersection_index}')
    plt.text(intersection_index, cumulative_variance[intersection_index - 1], f'({intersection_index}, {cumulative_variance[intersection_index - 1]:.2f})', 
             horizontalalignment='left', verticalalignment='bottom')

    plt.xlabel('Number of Principal Components')
    plt.ylabel('Cumulative Sum of Eigenvalues')
    plt.title('Scree Plot (Cumulative)')
    plt.legend()
    # plt.savefig("../../assignments/2/figures/scree_plot_cumulative_knn.png")
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 12), pca.eigen_values[:11], marker='o', linestyle='-', color='b')
    plt.xlabel('Principal Component')
    plt.ylabel('Eigenvalue')
    plt.title('Scree Plot (Individual)')
    # plt.savefig("../../assignments/2/figures/scree_plot_individual_eigen_knn.png")
    plt.show()

    return pca.transformed_data, pca.get_selected_feature_indices()
