# BaseMLib – A Lightweight Machine‑Learning Library

## Overview

**BaseMLib** is a pure‑Python library that implements a variety of classic and modern machine‑learning algorithms from scratch.

---

## Features

| Category | Algorithms | Highlights |
|---|---|---|
| **Probabilistic Models** | Gaussian Mixture Models (GMM) • Hidden Markov Models (HMM) • Kernel Density Estimation (KDE) | EM‑based fitting, custom covariance handling, missing‑data support |
| **Supervised Learning** | k‑Nearest Neighbours (kNN) • Linear Regression • Multi‑Layer Perceptron (MLP) • Recurrent Neural Network (RNN) | Batch and online training, multiple activation functions, early‑stopping, gradient checking |
| **Unsupervised / Dimensionality Reduction** | Principal Component Analysis (PCA) • Hierarchical Clustering | Full eigen‑decomposition, dendrogram generation |
| **Clustering & Density** | k‑Means Clustering (KMC) • Kernel Density Estimation (KDE) | Scalable implementations, silhouette scoring |
| **Utilities** | Performance measurement scripts, data loaders, visualisation helpers | Consistent API, reproducible RNG seeds |

## Repository Layout

```
BaseMLib/
├─ data/                # Sample datasets (large – excluded from default clone)
├─ models/              # One sub‑folder per algorithm
│   ├─ gmm/            # Gaussian Mixture Model implementation
│   ├─ hmm/            # Hidden Markov Model implementation
│   ├─ knn/            # k‑Nearest Neighbour implementation
│   ├─ mlp/            # Multi‑Layer Perceptron implementation
│   └─ …              # Other algorithms
├─ performance_measures/ # Scripts for benchmarking models
├─ requirements.txt      # Minimal dependencies (numpy, scipy, matplotlib)
└─ README.md            # **You are here!**
```

---

*Created by **Siddharth Agarwal** – 2024‑2025*
