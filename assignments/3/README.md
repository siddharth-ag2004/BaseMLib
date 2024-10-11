# Assignment 2
# 2022101062
# Siddharth Agarwal

# Report

## 2.1 Observations
Data is missing sum rows with Id multiples of 11


## 2.3

| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.62882096069869 |
| Micro Precision | 0.62882096069869 |
| Micro Recall    | 0.62882096069869 |
| Macro Precision | 0.3089460784313725 |
| Macro Recall    | 0.2946267563520724 |
| F1 Micro        | 0.62882096069869 |
| F1 Macro        | 0.30161655969353407 |

### Parameters

- Learning Rate: 0.1
- Hidden Layers: 2
- Neurons per Layer: [48, 16]
- Activation Function: Sigmoid
- Optimizer: Mini-batch
- Batch Size: 128
- Epochs: 500



## 2.4

| Metric          | Value      |
|-----------------|------------|
| Accuracy        | 0.6157205240174672 |
| Micro Precision | 0.6157205240174672 |
| Micro Recall    | 0.6157205240174672 |
| Macro Precision | 0.348466819221968  |
| Macro Recall    | 0.3400641025641026 |
| F1 Micro        | 0.6157205240174672 |
| F1 Macro        | 0.3442141882159497 |


## 2.5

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

- ChatGPT generated below code:
```python
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)
print(f"R-squared: {r2}")
```