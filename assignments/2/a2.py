import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from scipy.stats import multivariate_normal
from scipy.cluster.hierarchy import dendrogram, linkage
import os

sys.path.append("./../../")

from models.kmc.kmc import *
# from models.gmm.gmm import GMM
from models.pca.pca import *

print("Enter 1 for KMC")
print("Enter 2 for GMM")
print("Enter 3 for PCA")

choice = int(input())

if choice == 1:
    run_KMC()
elif choice == 3:
    run_PCA()
    run_sklearn_PCA()