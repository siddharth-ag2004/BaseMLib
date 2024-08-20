import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

class linearRegression:

    def split_data(self, df, train_ratio, val_ratio, test_ratio):
        train_data, val_data, test_data = np.split(df, [int(train_ratio*len(df)), int((train_ratio+val_ratio)*len(df))])
        print(len(train_data), len(val_data), len(test_data))
        self.x_train = train_data["x"]
        self.y_train = train_data["y"]
        # print(self.y_train)
        self.x_val = val_data["x"]
        self.y_val = val_data["y"]
        self.x_test = test_data["x"]
        self.y_test = test_data["y"]
        # print("Training set description:")
        # print(train_data.describe())
        # print("\nValidation set description:")
        # print(val_data.describe())
        # print("\nTest set description:")
        # print(test_data.describe())

    def linear_loss(self, b0, b1):
        size = len(self.x_train)
        del_loss_b0 = (np.sum(b0 + b1*self.x_train - self.y_train) * 2)/size
        del_loss_b1 = (np.sum((b0 + b1*self.x_train - self.y_train) * self.x_train) * 2)/size
        return del_loss_b0, del_loss_b1

    def loss(self, parameters):
        del_loss = np.zeros(self.k + 1)
        base = 0
        for i in range(self.k + 1):
            base += parameters[i]*(self.x_train**i)

        for i in range(self.k + 1):
            del_loss[i] = (np.sum((base - self.y_train) * 2 * self.x_train**i))/len(self.x_train) 

        return del_loss

    def linear_fit(self):
        eta = 0.01
        threshold = 0.000001
        b0 = 0
        b1 = 1
        count = 0
        while True:
            del_loss_b0, del_loss_b1 = self.loss(b0, b1)
            b0 -= eta * del_loss_b0
            b1 -= eta * del_loss_b1
            count += 1
            if abs(eta * del_loss_b0) < threshold and abs(eta * del_loss_b1) < threshold:
                break
        print(f"Converged in {count} iterations")
        return b0, b1
    
    def fit(self, k):
        self.k = k
        parameters = np.zeros(self.k + 1)
        # parameters -=1

        eta = 0.1
        threshold = 0.001
        count = 0
        while True:
            del_loss = self.loss(parameters)
            parameters -= eta * del_loss
            # print(parameters)
            count += 1
            if np.all(abs(eta * del_loss) < threshold):
                break
        print(f"Converged in {count} iterations")
        return parameters
    
    def linear_predict(self, b0, b1):
        
        return b0 + b1*self.x_test

    def predict(self, parameters):
        return np.sum(parameters[i]*self.x_test**i for i in range(self.k + 1))
    

start = time.time()

df = pd.read_csv("../../data/external/linreg.csv", engine="pyarrow")
df = df.sample(frac=1).reset_index(drop=True)

lr = linearRegression()
lr.split_data(df, 0.8, 0.1, 0.1)

# b0, b1 = lr.fit()
# print(b0, b1)

# y_pred = lr.predict(b0, b1)

parameters = lr.fit(10)
y_pred = lr.predict(parameters)


print(f"Predicted: {y_pred}, Actual: {lr.y_test}")
# for i in range(len(y_pred)):
    # print(f"Predicted: {y_pred[i]}, Actual: {lr.y_test[i]}")
# plt.scatter(lr.x_test, lr.y_test)
#make transparency 0.8

# plot xtest vs ypred using lossrider



# plt.scatter(lr.x_train, lr.y_train)
plt.scatter(lr.x_train, lr.y_train, alpha=0.2)
plt.scatter(lr.x_test, y_pred)
# plt.plot(lr.x_test, y_pred, color='red')
# plt.show()


print(f"Time taken: {time.time() - start} seconds")

