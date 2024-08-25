import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

class linearRegression:

    def split_data(self, df, train_ratio, val_ratio, test_ratio):
        train_data, val_data, test_data = np.split(df, [int(train_ratio*len(df)), int((train_ratio+val_ratio)*len(df))])
        # print(len(train_data), len(val_data), len(test_data))
        self.x_train = train_data["x"]
        self.y_train = train_data["y"]
        self.x_val = val_data["x"]
        self.y_val = val_data["y"]
        self.x_test = test_data["x"]
        self.y_test = test_data["y"]

    def loss(self, parameters):
        del_loss = np.zeros(self.k + 1)
        base = 0
        for i in range(self.k + 1):
            base += parameters[i] * (self.x_train**i)

        for i in range(self.k + 1):
            del_loss[i] = (np.sum((base - self.y_train) * 2 * self.x_train**i)) / len(self.x_train)

        return del_loss

    def fit(self, k):
        self.k = k
        parameters = np.zeros(self.k + 1)
        eta = 0.01
        threshold = 0.0001
        count = 0
        while True:
            del_loss = self.loss(parameters)
            parameters -= eta * del_loss
            count += 1
            # print(parameters)
            if np.all(abs(eta * del_loss) < threshold):
                break
        print(f"Converged in {count} iterations")
        return parameters

    def fit_l1_reg(self, k, lmbda):
        self.k = k
        parameters = np.zeros(self.k + 1)
        eta = 0.01
        threshold = 0.0001
        count = 0
        while True:
            del_loss = self.loss(parameters)
            parameters -= eta * (del_loss + lmbda *np.sign(parameters))
            count += 1
            # print(parameters)
            if np.all(abs(eta * del_loss) < threshold):
                break
        print(f"Converged in {count} iterations")
        return parameters
    
    def fit_l2_reg(self, k, lmbda):
        self.k = k
        parameters = np.zeros(self.k + 1)
        eta = 0.01
        threshold = 0.0001
        count = 0
        while True:
            del_loss = self.loss(parameters)
            parameters -= eta * (del_loss + 2* lmbda * parameters)
            count += 1
            # print(parameters)
            if np.all(abs(eta * (del_loss + 2* lmbda * parameters)) < threshold):
                break
        print(f"Converged in {count} iterations")
        return parameters
    
    def predict(self, parameters, x_values=None):
        if x_values is None:
            x_values = self.x_test
        y_test_np = np.array(self.y_test)
        y_pred = sum(parameters[i] * x_values**i for i in range(self.k + 1))
        
        if x_values is self.x_test:
            mse = np.sum((y_pred - y_test_np)**2) / len(y_test_np)
            variance = np.var(y_pred)
            std_dev = np.std(y_pred)
            print(f"MSE: {mse}")
            print(f"Variance: {variance}")
            print(f"Standard Deviation: {std_dev}")
        
        return y_pred