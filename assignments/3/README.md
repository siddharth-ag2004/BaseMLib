# Assignment 2
# 2022101062
# Siddharth Agarwal

# Report

# 2

## 2.1 Observations
Data is missing sum rows with Id multiples of 11

![Data](./figures/dataset_distribution_wine.png)

| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| fixed acidity | 8.311111 | 1.747595 | 4.6 | 15.9 |
| volatile acidity | 0.531339 | 0.179633 | 0.12 | 1.58 |
| citric acid | 0.268364 | 0.196686 | 0 | 1 |
| residual sugar | 2.532152 | 1.355917 | 0.9 | 15.5 |
| chlorides | 0.086933 | 0.047267 | 0.012 | 0.611 |
| free sulfur dioxide | 15.615486 | 10.250486 | 1 | 68 |
| total sulfur dioxide | 45.914698 | 32.782130 | 6 | 289 |
| density | 0.996730 | 0.001925 | 0.99007 | 1.00369 |
| pH | 3.311015 | 0.156664 | 2.74 | 4.01 |
| sulphates | 0.657708 | 0.170399 | 0.33 | 2 |
| alcohol | 10.442111 | 1.082196 | 8.4 | 14.9 |
| quality | 5.657043 | 0.805824 | 3 | 8 |


## 2.3

![Classification-Sweep](./figures/classification_single_label_sweep.png)        

Sweep link: <br>
https://wandb.ai/s1d-iiit-hyderabad/mlp_wine_quality/sweeps/1o315v77?nw=nwusers1d 
<br>

### Parameters Varied: 

| Parameters     | Values      |
|-----------------|------------|
| Learning Rate   | 0.01, 0.1 |
| Activation Function | Sigmoid, ReLU, Tanh |
| Optimizer | Batch, Mini-batch, SGD |
| Neurons per Layer | [48, 16], [64, 32] |
| Batch Size | 32, 128 |

### Parameters kept constant:

- Hidden Layers: 2
- Epochs: 500

Sweep table: <br>
https://wandb.ai/s1d-iiit-hyderabad/mlp_wine_quality/sweeps/1o315v77/table
<br>

Below Code can be run during eval to show table in markdown format:
```python
import pandas as pd
df = pd.read_csv('./table_regression.csv')
markdown_table = df.to_markdown(index=False)
print(markdown_table)
```


### Parameters for best model:

- Learning Rate: 0.01
- Hidden Layers: 2
- Neurons per Layer: [48, 16]
- Activation Function: sigmoid
- Optimizer: mini-batch
- Batch Size: 32
- Epochs: 500



## 2.4

| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.6244541484716157 |
| Micro Precision | 0.6244541484716157 |
| Micro Recall    | 0.6244541484716157 |
| Macro Precision | 0.33898133403083897 |
| Macro Recall    | 0.29057901478943865 |
| F1 Micro        | 0.6244541484716157 |
| F1 Macro        | 0.3129195231538005 |


## 2.5

### Effect of Non-linearity
Activation functions:
- Sigmoid
- ReLU
- Tanh
- Linear

#### Plot of Loss vs Epochs
![Loss vs Epochs](./figures/non_linearity.png)

### Effect of Learning Rate
Learning rates:
- 0.001
- 0.01
- 0.1
- 2

#### Plot of Loss vs Epochs
![Loss vs Epochs](./figures/learning_rate.png)

### Effect of Batch Size
Batch sizes:
- 32
- 64
- 128
- 731


#### Plot of Loss vs Epochs
![Loss vs Epochs](./figures/batch_size.png)

### Observations from graphs
Note: I had kept epochs as 500 for all runs in sweep due to it taking a lot of time to run. 
The above graphs have been plotted for 1000 epochs to get better idea of the trends.
Above runs have not been early stopped.

- Non-linearity: 
    - Sigmoid and Linear activation functions are not able to learn well as compared to ReLU and Tanh.
    - Sigmoid and Linear converge quicker compared to ReLU and Tanh. So early stopping was commented out.

- Learning Rate:
        - Learning rate of 1 results in lowest loss, however, due to its high value oscillations are observed resulting in sharp peeks.
        - Learning rate of 0.01 converges quicker compared to others.
        - Lesser learning rates take more time to converge but have smoother loss curves.

- Batch Size:
        - A very large batch size (731) results in slower convergence and to a higher loss.
        - Larger batch size also results in higher initial loss.
        - Lesser batch size (32) results in quicker convergence.

## 2.6

| Metric          | Value      |
|-----------------|------------|
| Exact Match Accuracy | 0.015 |
| Accuracy        | 0.66875 |
| Micro Precision | 0.48148148148148145 |
| Micro Recall    | 0.07400379506641366 |
| Micro F1 Score  | 0.12828947368421054 |
| Macro Precision | 0.5365613540647869 |
| Macro Recall    | 0.07208163136796722 |
| Macro F1 Score  | 0.12021449980584979 |
| Hamming Loss    | 0.33125 |



Best observed model:

| Parameters     | Values      |
|-----------------|------------|
| Hidden Layers   | 2 |
| Neurons per Layer | [48, 16] |
| Learning Rate   | 0.1 |
| Activation Function | Sigmoid |
| Optimizer | Mini-batch |
| Batch Size | 128 |
| Epochs | 100 |



## 2.7

### Observations and Analysis
The model predicts labels of the wine quality 5 with highest accuracy, followed by 6 and then 7. \
Accuracy of class 5 = 0.7522123893805309 \
Accuracy of class 6 = 0.5421686746987951 \      
Accuracy of class 7 = 0.30434782608695654 \
This can be reasoned by looking at the distribution of MEDV in the dataset(2.1) \
It can be seen that frequency of class 5 is highest, followed by 6 and then 7. \
Thus the model learns the patterns in the data well for class 5, followed by 6 and then 7. 

# 3

## 3.1

![Data](./figures/dataset_distribution_housing.png)
<br>
<br>
| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| CRIM | 3.611874 | 8.720192 | 0.006320 | 88.976200 |
| ZN | 11.211934 | 23.388876 | 0.000000 | 100.000000 |
| INDUS | 11.083992 | 6.835896 | 0.460000 | 27.740000 |
| CHAS | 0.069959 | 0.255340 | 0.000000 | 1.000000 |
| NOX | 0.554695 | 0.115878 | 0.385000 | 0.871000 |
| RM | 6.284634 | 0.702617 | 3.561000 | 8.780000 |
| AGE | 68.518519 | 27.999513 | 2.900000 | 100.000000 |
| DIS | 3.795043 | 2.105710 | 1.129600 | 12.126500 |
| RAD | 9.549407 | 8.707259 | 1.000000 | 24.000000 |
| TAX | 408.237154 | 168.537116 | 187.000000 | 711.000000 |
| PTRATIO | 18.455534 | 2.164946 | 12.600000 | 22.000000 |
| B | 356.674032 | 91.294864 | 0.320000 | 396.900000 |
| LSTAT | 12.715432 | 7.155871 | 1.730000 | 37.970000 |
| MEDV | 22.532806 | 9.197104 | 5.000000 | 50.000000 |


## 3.3

![Regression-Sweep](./figures/regression_sweep.png)

Sweep link: <br>
https://wandb.ai/s1d-iiit-hyderabad/mlp_regression/sweeps/i1tlpysq
<br>

| Parameters     | Values      |
|-----------------|------------|
| Learning Rate   |  0.01 |
| Activation Function | RelU |
| Optimizer | Batch |
| Neurons per Layer | [64, 32] |
| Batch Size | 32 |     
| Epochs | 500 |

Sweep table: <br>
https://wandb.ai/s1d-iiit-hyderabad/mlp_regression/sweeps/i1tlpysq/table

Below Code can be run during eval to show table in markdown format:
```python
import pandas as pd
df = pd.read_csv('./table_regression.csv')
markdown_table = df.to_markdown(index=False)
print(markdown_table)
```


## 3.4

| Metric          | Value      |
|-----------------|------------|
| Mean Squared Error | 14.66271759460181 |
| Mean Absolute Error | 2.6067825064540906 |
| Root Mean Squared Error | 3.8291928124086163 |
| R-squared | 0.8000550774457381 |

## 3.5

### Loss vs Epochs (MSE)
![Loss vs Epochs](./figures/logistic_regression_MSE.png)

### Loss vs Epochs (Cross Entropy)
![Loss vs Epochs](./figures/logistic_regression_BCE.png)

### Observations

- MSE results in lower loss compared to BCE.
- Loss in MSE is 0.14553735853020758 and in BCE is 8.00868952592971.
- Accuracy in both cases is 0.7142857142857143.
- Thus, both loss functions are able to learn the patterns in the data well, however, loss comparison is not a good metric to compare the performance of the models as the scales of the loss functions are different. 
- BCE is a better loss function for binary classification problems compared to MSE, as it converges quicker.

## 3.6

![Regression-True-Predicted](./figures/regression_true_vs_pred.png)

<br>
It can be observed that the model performs well for values between 10 - 25.
A reason for this is that through the histogram distribution of MEDV we can observe that most of the values lie between 10-25. /
Thus the model learns well for these values. /
For values outside this range, the model does not perform as well. /

# 4

## 4.1
Optimal number of dimesions = 6 (Captures 90% of data)

## 4.2
Autoencoder architecture:

- Input size = Output size = 11
- Reduced dimension: 6
- Hidden layers: 1
- Neurons per Hidden layer: [6]
- Learning rate: 0.5
- Activation function: ReLU
- Optimizer: Mini-batch
- Batch size: 32
- Epochs: 200

MSE: 0.008320459776596524

## 4.3

### KNN on Original Dataset

| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.30100516164085844 |
| Micro Precision | 0.30100516164085844 |
| Micro Recall    | 0.30100516164085844 |
| Macro Precision | 0.24074101625643107 |
| Macro Recall    | 0.2537047787764587 |
| F1 Micro        | 0.30100516164085844 |
| F1 Macro        | 0.24705295053705506 |

### KNN on Reduced Dataset
| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.21882640586797067 |
| Micro Precision | 0.21882640586797067 |
| Micro Recall    | 0.21882640586797067 |
| Macro Precision | 0.173683114032803 |
| Macro Recall    | 0.18140842400321375 |
| F1 Micro        | 0.21882640586797067 |
| F1 Macro        | 0.17746173376548022 |

### Comparison
The accuracy of KNN on original dataset is higher than on reduced dataset. \
This is because the reduced dataset has less information compared to the original dataset. \
The reduced dataset has only 6 dimensions compared to 11 in the original dataset. \
The reduced dataset captures 90% of the data, but still has less information compared to the original dataset. \
Moreover, the numerical (non-categorical) features are reduced to 6 dimensions, had I included deatures like mode, time, etc., the reduced dataset would have captured more information, and difference in accuracy would have been less. \
Hence, the accuracy of KNN on the reduced dataset is lower than on the original dataset.
Also capturing higher percent of data (example 95%), would still result in reduced size but with more information, and hence, higher accuracy. /
For example with $reduced_dimensions$=9 around 23% accuracy is achieved.




## 4.4

Sweep link: <br>
https://wandb.ai/s1d-iiit-hyderabad/mlp_wine_quality/runs/zotl2auk?nw=nwusers1d


| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.24093193859529954 |
| Micro Precision | 0.24093193859529954 |
| Micro Recall    | 0.24093193859529954 |
| Macro Precision | 0.1781521089681697 |
| Macro Recall    | 0.20356210616232503 |
| F1 Micro        | 0.24093193859529954 |
| F1 Macro        | 0.19001135971015862 |

Comparing the above metrics with KNN on reduced dataset, we can see that MLP has higher accuracy, precision, recall and F1 score compared to KNN on the same dataset. \
MLP is able to learn the patterns in the data better than KNN due to its higher complexity. \
MLP can model non-linear relationships better between the features and the target variable because of its activation functions (RelU in this case). \
KNN is a simple algorithm that uses distance metric to classify the data, and hence, is not able to learn the patterns as well as MLP. \
Hence, MLP has higher accuracy compared to KNN on the reduced dataset.




# Resources

- Used ChatGPT to fix error in plot code
```python
axs = axs.ravel()
for i in range(len(features), len(axs)):
        axs[i].axis('off')
```

- Used ChatGPT to fix error in below code:
```python
for layer in reversed(range(len(self.neurons_per_layer) + 1)):
        del_weights.append(np.dot(activations[layer].T, del_cost) / num_samples)
        del_biases.append(np.sum(del_cost, axis=0) / num_samples)
        if layer > 0:
        del_cost = np.dot(
                del_cost, self.weights[layer].T
        ) * self.derivative(activations[layer])
```

- Used ChatGPT to implement one-hot encoding:
```python
def custom_one_hot(y):
    unique_classes = np.unique(y)
    one_hot_encoded = np.zeros((len(y), len(unique_classes)))
    for i, label in enumerate(y):
        one_hot_encoded[i, unique_classes == label] = 1
    return one_hot_encoded
```

- Copilot generated below lines in sweep:
```python
"method": "random",
"metric": {"name": "val_accuracy", "goal": "maximize"}
```

- Copilot generated below code for early stopping:
```python
self.min_delta = 0.0001
self.patience = 5
self.best_val_loss = np.inf

if val_loss < self.best_val_loss - self.min_delta:
        self.best_val_loss = val_loss
        self.best_weights = [w.copy() for w in self.weights]
        self.best_biases = [b.copy() for b in self.biases]
        self.no_improvement_count = 0
else:
        self.no_improvement_count += 1

if self.no_improvement_count >= self.patience:
        print(f"Early stopping at epoch {epoch + 1}")
        self.early_stop = True
        break
```
- Second half of backpropagation code was generated by Copilot

- ChatGPT generated code for MultiLabelBinarizer (assuming its allowed as it was part of preprocessing)

- ChatGPT generated below code:
```python
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)
print(f"R-squared: {r2}")
```

- ChatGPT generated gradient check codes in regression and classification

- Chatgpt generated below code for mini-batch:
```python
if self.optimizer == "mini-batch":
        for i in range(0, x_train.shape[0], self.batch_size):
                x_batch = x_train[i : i + self.batch_size]
                y_batch = y_train[i : i + self.batch_size]
                del_weights, del_biases = self.backpropagation(x_batch, y_batch)
                self.update_params(del_weights, del_biases)
```

- ChatGPT generated below code for bce
```python
elif self.loss_function == "bce":
        epsilon = 1e-12 
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
```

