# Observations
Data is missing sum rows with Id multiples of 11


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