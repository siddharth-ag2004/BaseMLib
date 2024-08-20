import numpy as np
import pandas as pd
import time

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
            pass

    def split_data(self, df, train_ratio):
        if self.features is None:
            self.features = list(df.drop(columns=["track_genre"]).columns)
        
        train_data = df.sample(frac=train_ratio)
        self.x_train = train_data[self.features].values
        self.y_train = train_data["track_genre"].values
        test_data = df.drop(train_data.index)
        self.x_test = test_data[self.features].values
        self.y_test = test_data["track_genre"].values
        print(len(df))
        print(len(self.x_train), len(self.x_test))

    def predict(self):
        genre_predictions = []
        k_accuracy = {}
        # for k_test in range(80, 121):
        # for k_test in range(1, 101):
        i = 0
        correct = 0
        # self.k = k_test
        for test_point in self.x_test:
            distances = self.distance(self.x_train, test_point)
            k_smallest_idx = np.argpartition(distances, self.k)[:self.k]
            # k_smallest_idx = np.argsort(distances)[:self.k]
            k_smallest_label = self.y_train[k_smallest_idx]

            unique_labels, counts = np.unique(k_smallest_label, return_counts=True)
            mode_idx = np.argmax(counts)
            genre_predicted = unique_labels[mode_idx]
            
            genre_predictions.append(genre_predicted)

            # print(f"Predicted: {genre_predicted}, Actual: {self.y_test[i]}")
            correct += genre_predicted == self.y_test[i]
            i += 1
            # k_accuracy[k_test] = correct/len(self.y_test)
        # print(k_accuracy)
        print(f"Accuracy: {correct/len(self.y_test)}")
        # print(k_accuracy)
        # return genre_predictions

start = time.time()

df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
df = df.drop_duplicates(subset='track_name', keep='first')

for col in ["duration_ms", "popularity", "tempo", "loudness", "key", "time_signature"]:
    df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

knn = kNN(k=41, distance_metric="manhattan", features=["popularity", "loudness", "speechiness", "acousticness","instrumentalness", "liveness", "valence", "energy", "danceability","duration_ms", "tempo", "time_signature"])
knn.split_data(df, 0.8)
predictions = knn.predict()

print(f"Time taken: {time.time() - start} seconds")

