import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

class kNN:
    def __init__(self, k=3, distance_metric="euclidean", features=None):
        self.k = k
        self.distance_metric = distance_metric
        self.features = features

    def distance(self, data1, data2):
        if len(data2.shape) == 1:
            data2 = data2.reshape(1, -1)
        diff = data1 - data2

        if self.distance_metric == "euclidean":
            return np.sqrt(np.sum(diff**2, axis=1))
        
        elif self.distance_metric == "manhattan":
            return np.sum(np.abs(diff), axis=1)
        
        elif self.distance_metric == "cosine":
            dot_product = np.sum(data1 * data2, axis=1)
            norm_data1 = np.linalg.norm(data1, axis=1)
            norm_data2 = np.linalg.norm(data2, axis=1)
            cosine_similarity = dot_product / (norm_data1 * norm_data2)
            return 1 - cosine_similarity

    def split_data(self, x, y, train_ratio, val_ratio):
        """Modified split_data to handle both DataFrames and NumPy arrays"""
        # Shuffle the data
        if isinstance(x, pd.DataFrame):
            data = x.copy()
            data['y'] = y
            data = data.sample(frac=1, random_state=42).reset_index(drop=True)
            x = data[self.features].values
            y = data['y'].values
        else:
            indices = np.random.permutation(len(x))
            x = x[indices]
            y = y[indices]

        # Split the data
        train_end = int(len(x) * train_ratio)
        val_end = train_end + int(len(x) * val_ratio)

        self.x_train = x[:train_end]
        self.y_train = y[:train_end]
        self.x_val = x[train_end:val_end]
        self.y_val = y[train_end:val_end]
        self.x_test = x[val_end:]
        self.y_test = y[val_end:]

        print(len(self.x_train), len(self.x_val), len(self.x_test))

    def assign_data(self, x_train, y_train, x_val, y_val, x_test, y_test):
        self.x_train = x_train
        self.y_train = y_train
        self.x_val = x_val
        self.y_val = y_val
        self.x_test = x_test
        self.y_test = y_test

    def predict(self, is_test):
        genre_predictions = []
        i = 0
        correct = 0

        pred_x = self.x_test if is_test else self.x_val
        pred_y = self.y_test if is_test else self.y_val

        for test_point in pred_x:
            distances = self.distance(self.x_train, test_point)
            k_smallest_idx = np.argpartition(distances, self.k)[:self.k]
            k_smallest_label = self.y_train[k_smallest_idx]

            unique_labels, counts = np.unique(k_smallest_label, return_counts=True)
            mode_idx = np.argmax(counts)
            genre_predicted = unique_labels[mode_idx]

            genre_predictions.append(genre_predicted)
            correct += genre_predicted == pred_y[i]
            i += 1

        accuracy = correct / len(pred_y)
        print(f"Accuracy: {accuracy}")
        return genre_predictions, accuracy
