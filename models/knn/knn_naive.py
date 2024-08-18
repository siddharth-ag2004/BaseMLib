import pandas as pd

class kNN:
    def __init__(self, k, distance_metric, features):
        self.k = k
        self.distance_metric = distance_metric
        self.features = features
        # self.train_data = train_data
        # self.test_data = test_data

    def distance(self, data1, data2):
        if self.distance_metric == "euclidean":
            diff = data1[self.features] - data2[self.features]
            return (diff**2).sum()**0.5
        
        elif self.distance_metric == "manhattan":
            diff = data1[self.features] - data2[self.features]
            return diff.abs().sum()
        
        elif self.distance_metric == "cosine":
            pass


    def split_data(self, df, train_ratio):
        train_data = df.sample(frac=train_ratio)
        x_train = train_data.drop(columns=["track_genre"])
        y_train = train_data["track_genre"]
        test_data = df.drop(train_data.index)
        x_test = test_data.drop(columns=["track_genre"])
        y_test = test_data["track_genre"]
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test




    def predict(self):
        predictions = []
        for i in range(len(self.x_test)):
            genre_distance = []
            for j in range(len(self.x_train)):
                dist = self.distance(self.x_test.iloc[i], self.x_train.iloc[j])
                genre_distance.append((dist, self.y_train.iloc[j]))
            genre_distance.sort()
            genre_distance = genre_distance[:self.k]
            labels = [label for _, label in genre_distance]
            print(labels)
            prediction = max(set(labels), key=labels.count)
            predictions.append(prediction)
            print(f"Predicted: {prediction}, Actual: {self.y_test.iloc[i]}")
            #count of actual genre in the k nearest neighbors
            print(labels.count(self.y_test.iloc[i]))
        return predictions
    
    def accuracy(self, predictions):
        correct = 0
        for i in range(len(predictions)):
            if predictions[i] == self.y_test.iloc[i]:
                correct += 1
        return correct / len(predictions)
    

    def fit(self, df, train_ratio):
        self.split_data(df, train_ratio)
        predictions = self.predict()
        acc = self.accuracy(predictions)
        return acc
    

df = pd.read_csv("../../data/external/spotify.csv", engine="pyarrow")
# df = pd.read_csv("../../data/external/spotify-2/test.csv", engine="pyarrow")
df = df.drop_duplicates(subset='track_name', keep='first')

df["duration_ms"] = (df["duration_ms"]-df["duration_ms"].min())/(df["duration_ms"].max() - df["duration_ms"].min())
df["popularity"] = (df["popularity"]-df["popularity"].min())/(df["popularity"].max() - df["popularity"].min())
df["tempo"] = (df["tempo"]-df["tempo"].min())/(df["tempo"].max() - df["tempo"].min())
df["loudness"] = (df["loudness"]-df["loudness"].min())/(df["loudness"].max() - df["loudness"].min())
df["key"] = (df["key"]-df["key"].min())/(df["key"].max() - df["key"].min())
df["time_signature"] = (df["time_signature"]-df["time_signature"].min())/(df["time_signature"].max() - df["time_signature"].min())
        
knn = kNN(20, "euclidean", ["danceability", "popularity", "loudness", "energy", "instrumentalness", "liveness", "valence", "acousticness", "speechiness"])
acc = knn.fit(df, 0.9)
print(acc)
