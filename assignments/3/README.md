# Observations
Data is missing sum rows with Id multiples of 11


# Resources

- Used ChatGPT to fix error in plot code
```python
axs = axs.ravel()
for i in range(len(features), len(axs)):
        axs[i].axis('off')
```
