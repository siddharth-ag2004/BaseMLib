import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from scipy.stats import multivariate_normal
from scipy.cluster.hierarchy import dendrogram, linkage
import os

sys.path.append("./../../")

from models.kmc.kmc import *
from models.gmm.gmm import *
from models.pca.pca import *

print("Enter 1 for KMC")
print("Enter 2 for GMM")
print("Enter 3 for PCA")
print("Enter 4 for PCA + Clustering")

choice = int(input())

df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
df['vit'] = df['vit'].apply(np.array)

x = np.vstack(df['vit'].values)
y = df['words'].values

# df = pd.read_csv("../../data/data.csv")
# x = df[['x', 'y']].values
# y = df['color'].values

k2 = 4

if choice == 1:
    run_KMC(3,x,y)
    elbow_method(x,y)
elif choice == 2:
    run_GMM(x,y)
    run_sklearn_GMM(3, x,y)
elif choice == 3:
    run_PCA(x,y)
    run_sklearn_PCA(x,y)
elif choice == 4:
    # print(reduced_data.shape)
    run_KMC(k2,x,y)
    reduced_data = scree_plot(x,y)
    elbow_method(reduced_data,y)
    run_KMC(9,reduced_data,y)
    print(reduced_data.shape)
    run_GMM(k2, reduced_data,y)
    # print(reduced_data.shape)

