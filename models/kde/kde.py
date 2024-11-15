import numpy as np
import matplotlib.pyplot as plt
import sys

# sys.path.append("../")

# from gmm.gmm import *


class KDE:
    def __init__(self, kernel='gaussian', bandwidth=1.0):
        self.kernel = kernel
        self.bandwidth = bandwidth
        self.data = None

    def fit(self, data):
        self.data = np.array(data)
        
    def _kernel_function(self, u):
        if self.kernel == 'box':
            return 0.5 * (np.abs(u) <= 1).astype(float)
        elif self.kernel == 'gaussian':
            return (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * u ** 2)
        elif self.kernel == 'triangular':
            return np.maximum(1 - np.abs(u), 0)

    def predict(self, x):
        x = np.atleast_2d(x)
        n, d = self.data.shape
        densities = np.zeros(len(x))
        
        for i, point in enumerate(x):
            distances = (self.data - point) / self.bandwidth
            kernel_values = self._kernel_function(np.linalg.norm(distances, axis=1))
            densities[i] = np.sum(kernel_values) / (n * self.bandwidth ** d)
        
        return densities

    def visualize(self, grid_points=100):
        x_min, y_min = np.min(self.data, axis=0) - 1
        x_max, y_max = np.max(self.data, axis=0) + 1
        x_grid, y_grid = np.meshgrid(
            np.linspace(x_min, x_max, grid_points),
            np.linspace(y_min, y_max, grid_points)
        )
        grid_shape = x_grid.shape
        grid_points = np.c_[x_grid.ravel(), y_grid.ravel()]
        
        densities = self.predict(grid_points).reshape(grid_shape)
        
        plt.figure(figsize=(8, 6))
        plt.contourf(x_grid, y_grid, densities, levels=10, cmap='viridis')
        plt.colorbar(label='Density')
        # plt.scatter(self.data[:, 0], self.data[:, 1], color='red', s=10, label='Data')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(f'2D Kernel Density Estimate ({self.kernel.capitalize()} Kernel)')
        plt.legend()
        plt.savefig("../../assignments/5/figures/2_kde.png")
        plt.show()


def generate_data():
    np.random.seed(0)

    n_samples = 3000
    n_samples_inner = 500
    outer_radius = 5
    inner_radius = 1

    outer_circle = np.sqrt(np.random.rand(n_samples, 1)) * outer_radius
    outer_angle = np.random.rand(n_samples, 1) * 2 * np.pi

    inner_circle = np.sqrt(np.random.rand(n_samples_inner, 1)) * inner_radius
    inner_angle = np.random.rand(n_samples_inner, 1) * 2 * np.pi

    outer_x = outer_circle * np.cos(outer_angle)
    outer_y = outer_circle * np.sin(outer_angle)

    inner_x = inner_circle * np.cos(inner_angle) + 2
    inner_y = inner_circle * np.sin(inner_angle) + 2

    outer_data = np.hstack((outer_x, outer_y))
    inner_data = np.hstack((inner_x, inner_y))
    data = np.vstack((outer_data, inner_data))

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], s=10)
    plt.axis('equal')
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Generated Data")
    plt.savefig("../../assignments/5/figures/2_generated_data.png")
    plt.show()

    return data


# def kde_gmm(data):

#     kde = KDE(kernel='gaussian', bandwidth=1.5)
#     kde.fit(data)
#     kde.visualize(grid_points=100)

#     gmm = GMM(k=2, x=data, y=None)
#     gmm.fit()
#     gmm_labels = np.argmax(gmm.getMembership(), axis=1)
#     means = gmm.getParams()[1]

#     plt.figure(figsize=(8, 6))
#     plt.scatter(data[:, 0], data[:, 1], c=gmm_labels, s=5, cmap='viridis', label="Data")
#     plt.scatter(means[:, 0], means[:, 1], color='red', marker='x', s=100, label="GMM Means")
#     plt.xlabel("X")
#     plt.ylabel("Y")
#     plt.axis('equal')
#     plt.title('Gaussian Mixture Model Clustering')
#     plt.legend()
#     plt.savefig("../../assignments/5/figures/2_gmm_custom_2.png")
#     plt.show()

#     gmm = GMM(k=4, x=data, y=None)
#     gmm.fit()
#     gmm_labels = np.argmax(gmm.getMembership(), axis=1)
#     means = gmm.getParams()[1]

#     plt.figure(figsize=(8, 6))
#     plt.scatter(data[:, 0], data[:, 1], c=gmm_labels, s=5, cmap='viridis', label="Data")
#     plt.scatter(means[:, 0], means[:, 1], color='red', marker='x', s=100, label="GMM Means")
#     plt.xlabel("X")
#     plt.ylabel("Y")
#     plt.axis('equal')
#     plt.title('Gaussian Mixture Model Clustering (k=4)')
#     plt.legend()
#     plt.savefig("../../assignments/5/figures/2_gmm_custom_4.png")
#     plt.show()



# def task_2():
#     data = generate_data()
#     kde_gmm(data)

# task_2()