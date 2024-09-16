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
        data_variance = np.sum(np.var(self.centre_data, axis=0))
        variance_captured = np.sum(self.eigen_values[:self.n_components])
        print("Ratio: ", variance_captured/data_variance)
        if  variance_captured/data_variance > 0.9:
            return True
        else:
            return False


def run_PCA():
    df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    df['vit'] = df['vit'].apply(np.array)

    x = np.vstack(df['vit'].values)
    y = df['words'].values

    pca = PCA(2, x, y)
    pca.fit()
    pca.transform()
    # pca.checkPCA()
    print(pca.transformed_data)
    print(pca.checkPCA())

    plt.scatter(pca.transformed_data[:, 0], pca.transformed_data[:, 1])
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('2D PCA Plot')
    plt.show()


    pca_3d = PCA(3, x, y)
    pca_3d.fit()
    pca_3d.transform()
    print(pca_3d.transformed_data)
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

    plt.show()

def run_sklearn_PCA():
    from sklearn.decomposition import PCA
    df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
    df['vit'] = df['vit'].apply(np.array)

    x = np.vstack(df['vit'].values)
    y = df['words'].values

    pca = PCA(2)
    pca.fit(x)
    x_transformed = pca.transform(x)
    plt.scatter(x_transformed[:, 0], x_transformed[:, 1])
    plt.show()

run_PCA()