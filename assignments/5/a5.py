import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

import sys

sys.path.append("../../")
from models.kde.kde import KDE, generate_data
from models.hmm.hmm import main_hmm, visualisation
from models.gmm.gmm import GMM
from models.rnn.bits_count import run_bit_counting_rnn



def kde_gmm(data):

    kde = KDE(kernel='gaussian', bandwidth=1.5)
    kde.fit(data)
    kde.visualize(grid_points=100)

    gmm = GMM(k=2, x=data, y=None)
    gmm.fit()
    gmm_labels = np.argmax(gmm.getMembership(), axis=1)
    means = gmm.getParams()[1]

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=gmm_labels, s=5, cmap='viridis', label="Data")
    plt.scatter(means[:, 0], means[:, 1], color='red', marker='x', s=100, label="GMM Means")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.title('Gaussian Mixture Model Clustering')
    plt.legend()
    plt.savefig("../../assignments/5/figures/2_gmm_custom_2.png")
    plt.show()

    gmm = GMM(k=4, x=data, y=None)
    gmm.fit()
    gmm_labels = np.argmax(gmm.getMembership(), axis=1)
    means = gmm.getParams()[1]

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=gmm_labels, s=5, cmap='viridis', label="Data")
    plt.scatter(means[:, 0], means[:, 1], color='red', marker='x', s=100, label="GMM Means")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis('equal')
    plt.title('Gaussian Mixture Model Clustering (k=4)')
    plt.legend()
    plt.savefig("../../assignments/5/figures/2_gmm_custom_4.png")
    plt.show()

def task_2():
    data = generate_data()
    kde_gmm(data)




print("Enter 1 for KDE")
print("Enter 2 for HMM")
print("Enter 3 for Counting Bits")

choice = int(input())

if choice == 1:
    task_2()
elif choice == 2:
    visualisation()
    main_hmm()
elif choice == 3:
    run_bit_counting_rnn()

