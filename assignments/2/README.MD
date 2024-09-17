# Assignment 2
# 2022101062
# Siddharth Agarwal

# Report

## Task 3.2 (K Means Clustering)

### Words Dataset

#### Elbow Point
![Elbow](./figures/kmc_elbow_words.png)

From the above graph, the first occurrence of a reduced slope is observed at k = 6, indicating a potential elbow point. However, this point may vary with different samplings of the initial cluster centers (for example 5).

$kmeans1$ = 6

#### Clustering

![KMeans](./figures/kmeans1_words.png)

### Clusters

#### Cluster 1
'drive' 'sing' 'listen' 'dive' 'flame' 'knock' 'exit' 'brick' 'smile'
 'bullet' 'bury' 'download' 'hard' 'bend' 'fight' 'call' 'fly' 'face'
 'kneel' 'scream' 'kiss' 'selfie' 'catch' 'hit' 'paint' 'far' 'cry'
 'notebook' 'sleep' 'baseball' 'hollow' 'clean' 'basket' 'empty' 'slide'
 'drink' 'draw' 'pray' 'arrest' 'email' 'buy' 'burn' 'fire' 'close'
 'angry' 'lazy' 'scary' 'hang' 'skate' 'hammer' 'book' 'tattoo' 'earth'
 'fingerprints' 'tank' 'enter' 'key' 'swim' 'happy' 'loud' 'love' 'cook'
 'basketball' 'arrow' 'recycle' 'cut' 'shoe' 'walk' 'sunny'

#### Cluster 2
'eraser' 'carrot' 'brush' 'feather' 'spoon' 'pencil' 'knit' 'sweater'
 'cigarette' 'pear' 'peacock' 'flute' 'scissor' 'badminton' 'finger'
 'toothbrush' 'screwdriver' 'teaspoon' 'length' 'sword' 'knife'
 'toothpaste' 'comb' 'fork' 'paintbrush'

#### Cluster 3
'deer' 'rose' 'needle' 'fishing' 'bear' 'spider' 'shark' 'grass'
 'giraffe' 'forest' 'lizard' 'frog' 'puppet' 'lake' 'climb' 'monkey'
 'roof' 'stairs' 'starfish' 'plant' 'bucket' 'puppy' 'feet' 'fish'
 'saturn' 'fruit' 'grape' 'door' 'mouse' 'ladder' 'candle' 'igloo'
 'goldfish' 'bird' 'spiderman' 'tree' 'beetle' 'snake' 'dustbin' 'rain'
 'airplane' 'pizza' 'dragonfly' 'parachute' 'butterfly' 'lantern'
 'elephant' 'rainy' 'wheel' 'bicycle' 'windmill' 'crocodile'

#### Cluster 4
'panda' 'ape' 'sit' 'cat' 'eat' 'cow' 'dig' 'run' 'clap' 'pull' 'van'
 'sun' 'sad' 'ant' 'bee' 'zip' 'tomato' 'pant' 'potato'

#### Cluster 5
'postcard' 'calendar' 'envelope'

#### Cluster 6
'helicopter' 'table' 'mug' 'gym' 'passport' 'rifle' 'bed' 'microwave'
 'microphone' 'jacket' 'bench' 'boat' 'laptop' 'chair' 'clock' 'oven'
 'calculator' 'pillow' 'ambulance' 'television' 'throne' 'tent' 'camera'
 'car' 'loudspeaker' 'telephone' 'stove' 'toaster' 'keyboard' 'radio'
 'truck' 'suitcase'

#### Cost 

3955.0104632983403

### 2d Dataset

#### Clustering
![KMeans](./figures/kmc_2d.png)

#### Elbow Point
![Elbow](./figures/kmc_elbow_2d.png)

From the above graph, it is clear that the elbow point is at k = 3 (rate of reduction decreases significantly).


## Task 5.2 (PCA)

### Visualizing the data in 2D
![PCA](./figures/pca_2d.png)

### Visualizing the data in 3D
![PCA](./figures/pca_3d.png)


## Task 6.1 (Kmc with k = $k2$)

$k2$ = 4

![KMeans](./figures/k2_words.png)

### Clusters

#### Cluster 1

'rose' 'eraser' 'table' 'carrot' 'brick' 'fishing' 'grass' 'forest'
 'brush' 'mug' 'feather' 'spoon' 'lake' 'passport' 'roof' 'stairs' 'plant'
 'microwave' 'notebook' 'cigarette' 'microphone' 'bench' 'bucket' 'boat'
 'flute' 'scissor' 'laptop' 'door' 'badminton' 'chair' 'mouse' 'ladder'
 'finger' 'candle' 'igloo' 'clock' 'oven' 'calculator' 'tree' 'envelope'
 'skate' 'hammer' 'toothbrush' 'screwdriver' 'snake' 'fingerprints'
 'teaspoon' 'length' 'dustbin' 'rain' 'pizza' 'throne' 'tent' 'sword'
 'loudspeaker' 'telephone' 'stove' 'rainy' 'knife' 'toothpaste' 'wheel'
 'bicycle' 'toaster' 'comb' 'shoe' 'walk' 'keyboard' 'fork' 'radio'
 'truck' 'suitcase' 'paintbrush'

#### Cluster 2

'drive' 'sing' 'listen' 'dive' 'flame' 'sit' 'knock' 'exit' 'smile'
 'bury' 'download' 'eat' 'postcard' 'hard' 'bend' 'fight' 'call' 'fly'
 'face' 'kneel' 'selfie' 'hit' 'paint' 'far' 'dig' 'cry' 'run' 'clap'
 'sleep' 'puppy' 'clean' 'sad' 'empty' 'fish' 'slide' 'drink' 'draw'
 'pray' 'arrest' 'email' 'buy' 'bird' 'burn' 'fire' 'close' 'angry' 'lazy'
 'scary' 'hang' 'book' 'tattoo' 'earth' 'tank' 'enter' 'key' 'swim'
 'happy' 'loud' 'love' 'cook' 'recycle' 'cut' 'sunny'

#### Cluster 3

'deer' 'panda' 'ape' 'helicopter' 'cat' 'bear' 'shark' 'giraffe' 'lizard'
 'frog' 'gym' 'monkey' 'rifle' 'cow' 'pencil' 'bed' 'starfish' 'van' 'sun'
 'feet' 'pear' 'peacock' 'saturn' 'fruit' 'grape' 'ant' 'goldfish' 'bee'
 'beetle' 'camera' 'tomato' 'dragonfly' 'butterfly' 'car' 'lantern'
 'elephant' 'pant' 'windmill' 'potato' 'crocodile'

#### Cluster 4

'needle' 'spider' 'bullet' 'puppet' 'climb' 'scream' 'kiss' 'catch'
 'pull' 'knit' 'sweater' 'baseball' 'hollow' 'jacket' 'basket' 'calendar'
 'spiderman' 'pillow' 'airplane' 'ambulance' 'television' 'zip'
 'parachute' 'basketball' 'arrow'

#### Cost
4093.187208456439


## Task 6.2 (KMC + PCA)

### Scree Plot

Individual Eigen Values

![ScreePlot](./figures/scree_plot_individual_eigen.png)

Cumulative Eigen Values

![ScreePlot](./figures/scree_plot_cumulative_eigen.png)

### Optimal Dimensions

Assuming optimal number of dimensions to be those which capture 90% of the variance.

So optimal number of dimensions = 107

### Elbow Method on Reduced Dataset

![Elbow](./figures/kmc_pca_elbow.png)

### Optimal k

From the above graph, the elbow point is observed at k = 8.

So $kmeans3$ = 8

### Performing KMC on k = $kmeans3$

![KMeans](./figures/kmeans3_words.png)


### Clusters
<!-- ['deer' 'panda' 'ape' 'cat' 'bear' 'spider' 'giraffe' 'lizard' 'frog'
 'fly' 'monkey' 'cow' 'mouse' 'ant' 'bird' 'spiderman' 'bee' 'beetle'
 'snake' 'airplane' 'dragonfly' 'butterfly' 'elephant' 'crocodile']
['needle' 'table' 'stairs' 'bench' 'chair' 'ladder' 'clock' 'throne'
 'wheel' 'windmill' 'comb']
['listen' 'flame' 'sit' 'bury' 'download' 'eat' 'hard' 'fight' 'call'
 'hit' 'far' 'dig' 'cry' 'run' 'sleep' 'clean' 'sad' 'pray' 'arrest' 'buy'
 'burn' 'fire' 'close' 'angry' 'lazy' 'scary' 'hang' 'enter' 'happy'
 'loud' 'love' 'recycle' 'cut']
['rose' 'fishing' 'shark' 'grass' 'forest' 'lake' 'rifle' 'plant'
 'baseball' 'puppy' 'feet' 'boat' 'pear' 'fish' 'flute' 'fruit' 'grape'
 'tree' 'skate' 'length' 'rain' 'swim' 'car' 'pant' 'rainy' 'bicycle']
['carrot' 'starfish' 'saturn' 'igloo' 'goldfish' 'tomato' 'potato']
['sing' 'dive' 'smile' 'mug' 'puppet' 'face' 'climb' 'kneel' 'scream'
 'kiss' 'selfie' 'roof' 'clap' 'bucket' 'basket' 'drink' 'finger' 'candle'
 'camera' 'loudspeaker' 'telephone' 'stove' 'basketball' 'shoe' 'walk'
 'sunny' 'radio']
['drive' 'knock' 'exit' 'brick' 'bullet' 'brush' 'postcard' 'spoon' 'bend'
 'passport' 'catch' 'paint' 'notebook' 'pull' 'cigarette' 'hollow' 'empty'
 'slide' 'scissor' 'laptop' 'door' 'draw' 'calendar' 'email' 'oven'
 'calculator' 'envelope' 'hammer' 'book' 'tattoo' 'earth' 'fingerprints'
 'teaspoon' 'dustbin' 'tank' 'pizza' 'key' 'zip' 'sword' 'knife' 'cook'
 'arrow' 'keyboard' 'truck']
['helicopter' 'eraser' 'feather' 'gym' 'pencil' 'bed' 'microwave' 'knit'
 'van' 'sweater' 'microphone' 'jacket' 'sun' 'peacock' 'badminton'
 'pillow' 'toothbrush' 'screwdriver' 'ambulance' 'television' 'tent'
 'parachute' 'lantern' 'toothpaste' 'toaster' 'fork' 'suitcase'
 'paintbrush'] -->

#### Cluster 1

'deer' 'panda' 'ape' 'cat' 'bear' 'spider' 'giraffe' 'lizard' 'frog'
 'fly' 'monkey' 'cow' 'mouse' 'ant' 'bird' 'spiderman' 'bee' 'beetle'
 'snake' 'airplane' 'dragonfly' 'butterfly' 'elephant' 'crocodile'

#### Cluster 2

'needle' 'table' 'stairs' 'bench' 'chair' 'ladder' 'clock' 'throne'
 'wheel' 'windmill' 'comb'

#### Cluster 3

'listen' 'flame' 'sit' 'bury' 'download' 'eat' 'hard' 'fight' 'call'
 'hit' 'far' 'dig' 'cry' 'run' 'sleep' 'clean' 'sad' 'pray' 'arrest' 'buy'
 'burn' 'fire' 'close' 'angry' 'lazy' 'scary' 'hang' 'enter' 'happy'
 'loud' 'love' 'recycle' 'cut'

#### Cluster 4

'rose' 'fishing' 'shark' 'grass' 'forest' 'lake' 'rifle' 'plant'
 'baseball' 'puppy' 'feet' 'boat' 'pear' 'fish' 'flute' 'fruit' 'grape'
 'tree' 'skate' 'length' 'rain' 'swim' 'car' 'pant' 'rainy' 'bicycle'

#### Cluster 5

'carrot' 'starfish' 'saturn' 'igloo' 'goldfish' 'tomato' 'potato'

#### Cluster 6

'sing' 'dive' 'smile' 'mug' 'puppet' 'face' 'climb' 'kneel' 'scream'
 'kiss' 'selfie' 'roof' 'clap' 'bucket' 'basket' 'drink' 'finger' 'candle'
 'camera' 'loudspeaker' 'telephone' 'stove' 'basketball' 'shoe' 'walk'
 'sunny' 'radio'

#### Cluster 7

'drive' 'knock' 'exit' 'brick' 'bullet' 'brush' 'postcard' 'spoon' 'bend'
 'passport' 'catch' 'paint' 'notebook' 'pull' 'cigarette' 'hollow' 'empty'
 'slide' 'scissor' 'laptop' 'door' 'draw' 'calendar' 'email' 'oven'
 'calculator' 'envelope' 'hammer' 'book' 'tattoo' 'earth' 'fingerprints'
 'teaspoon' 'dustbin' 'tank' 'pizza' 'key' 'zip' 'sword' 'knife' 'cook'
 'arrow' 'keyboard' 'truck'

#### Cluster 8

'helicopter' 'eraser' 'feather' 'gym' 'pencil' 'bed' 'microwave' 'knit'
 'van' 'sweater' 'microphone' 'jacket' 'sun' 'peacock' 'badminton'
 'pillow' 'toothbrush' 'screwdriver' 'ambulance' 'television' 'tent'
 'parachute' 'lantern' 'toothpaste' 'toaster' 'fork' 'suitcase'
 'paintbrush'

#### Cost

3449.2219241085527



## Task 6.3 (GMM with k = $k2$)

### GMM Clustering

![GMM](./figures/k2_gmm_words.png)

Likelihood: -1478.212435489011

## Task 6.4 (GMM + PCA)

### AIC Plot for GMM

![AIC](./figures/gmm_aic_reduced.png)

### BIC Plot for GMM

![BIC](./figures/gmm_bic_reduced.png)

### Optimal k

From the above graphs, the optimal k is observed to be 5 (Minimum value of BIC).
However it  varies and is also seen to be 4.

Therefore    
$kgmm3$ = 5

### Performing GMM on k = $kgmm3$

![GMM](./figures/kgmm3_gmm_words.png)


## Task 9.1 (PCA + KNN)

I have removed non numerical columns from the dataset and performed PCA on the reduced dataset.
Since key, mode and time-signature are categorical columns, I have also removed them.
So I have performed PCA on dataset consisting of 11 columns

### Scree Plot

Individual Eigen Values

![ScreePlot](./figures/scree_plot_individual_eigen_knn.png)


Cumulative Eigen Values

![ScreePlot](./figures/scree_plot_cumulative_knn.png)


### Optimal Number of Dimensions

Assuming optimal number of dimensions to be those which capture 90% of the variance.

Optimal number of dimensions = 6


## Task 9.2

### Evaluation Metrics

Metrics | Value
--- | ---
Accuracy | 0.24246128769356154
Micro Precision | 0.24246128769356154
Micro Recall | 0.24246128769356154
Macro Precision | 0.19115643948240923
Macro Recall | 0.20300145834833747
F1 Micro | 0.24246128769356154
F1 Macro | 0.19690096888160216

<br>

### Assignment 1 vs Assignment 2
<br>

Metrics | Assignment 1 | Assignment 2
--- | --- | ---
Accuracy | 0.2867427329530019 | 0.24246128769356154
Micro Precision | 0.2867427329530019 | 0.24246128769356154
Micro Recall | 0.2867427329530019 | 0.24246128769356154
Macro Precision | 0.2415906825696 | 0.19115643948240923
Macro Recall | 0.24183080154821063 | 0.20300145834833747
F1 Micro | 0.2867427329530019 | 0.24246128769356154
F1 Macro | 0.24171068242448096 | 0.19690096888160216


### Plot of inference time

![Inference Time](./figures/knn_inference_time.png)

Time taken on Complete Dataset: 12.466231107711792
<br>
Time taken on Reduced Dataset: 11.910530090332031

### Observations

As is observed, accuracy has been reduced. 
<br>
This could be due to the removal of columns which could have been useful in determining the genre of the track.
<br>
A lot of time is not saved as reduction in dimensions is not significant.

# Resources:

- Copilot generated below code:
```python
def distance(self, points, centers):
        return np.linalg.norm(points[:, np.newaxis] - centers, axis=2)
```

-Scikit learn Gmm parameters :
https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_init.html

- Copilot generated below code:
``` python
for i in range(self.k):
        self.gamma[:, i] = self.weights[i] * multivariate_normal.pdf(self.x, mean=self.means[i], cov=self.covariances[i])
```

- ChatGPT generated below code to add epsilon to the covariance matrix diagonal when I was getting error:
https://chatgpt.com/share/66e52d3d-6a14-8010-be03-caf3db02faf6
```python
self.covariances[i] += np.eye(self.n_features) * 1e-6
```

- Claude generated plot code:
```python
plt.figure(figsize=(10, 8))
plt.scatter(x[:, 0], x[:, 1], c=y)
plt.colorbar(label='Color')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Raw Data Visualization')
plt.show()

plt.show()
```

- Below lines generated by Copilot (Iterative code written by me, vectorized by Copilot):
```python
self.n_samples, self.n_features = x.shape
```

```python
self.means = self.x[np.random.choice(self.n_samples, self.k, replace=False)]
self.covariances = np.array([np.eye(self.n_features) for _ in range(self.k)])
```

```python
self.covariances = np.zeros((self.k, self.n_features, self.n_features))
for i in range(self.k):
        self.covariances[i] = np.dot(self.gamma[:, i] * (self.x - self.means[i]).T, self.x - self.means[i]) / Nk[i]
        self.covariances[i] += np.eye(self.n_features) * 1e-2  # Regularization
```

- Below sorting code generated by Copilot:
```python
idx = self.eigen_values.argsort()[::-1]
self.eigen_values = self.eigen_values[idx]
self.eigen_vectors = self.eigen_vectors[:, idx]
```

```python
self.principal_components = self.eigen_vectors[:, :self.n_components]
```

- Below code generated by ChatGPT:
```python
# Use distinct colors for points
colors = np.random.rand(pca_3d.transformed_data.shape[0])
# Increase marker size for better visibility
ax.scatter(pca_3d.transformed_data[:, 0], 
        pca_3d.transformed_data[:, 1], 
        pca_3d.transformed_data[:, 2], 
        c=colors, s=50, cmap='viridis')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
ax.set_title('3D PCA Plot')
# Set a good initial viewing angle
ax.view_init(elev=30, azim=120)
plt.show()
```

- Below code generated by ChatGPT:
```python
def checkPCA(self):
        data_variance = np.sum(np.var(self.centre_data, axis=0))
        variance_captured = np.sum(self.eigen_values[:self.n_components])

        if  variance_captured/data_variance > 0.9:
            return True
        else:
            return False
```

- Changed code to take log to prevent overflow error:
```python
def e_step(self):
        self.gamma = np.zeros((self.n_samples, self.k))
        for i in range(self.k):
            self.gamma[:, i] = self.weights[i] * multivariate_normal.pdf(self.x, mean=self.means[i], cov=self.covariances[i])

        self.gamma = np.clip(self.gamma, 1e-10, None)
        self.gamma /= np.sum(self.gamma, axis=1, keepdims=True)
```
Changed code generated by ChatGPT:
```python
def e_step(self):
        log_likelihoods = np.zeros((self.n_samples, self.k))
        for i in range(self.k):
                log_likelihoods[:, i] = np.log(self.weights[i]) + multivariate_normal.logpdf(self.x, mean=self.means[i], cov=self.covariances[i])

        # Use logsumexp for numerical stability
        log_sum_exp = logsumexp(log_likelihoods, axis=1)
        self.gamma = np.exp(log_likelihoods - log_sum_exp[:, np.newaxis])
```

- ChatGPT generated below code to find intersection point in matplotlib
```python
intersection_index = np.argmax(cumulative_variance >= 0.9) + 1  # +1 to match principal component numbers
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(pca.eigen_values) + 1), cumulative_variance, label='Cumulative Explained Variance')
plt.axhline(y=0.9, color='r', linestyle='--', label='90% Variance Threshold')

plt.scatter(intersection_index, cumulative_variance[intersection_index - 1], color='g', s=100, edgecolor='black', label=f'Intersection at PC {intersection_index}')
plt.text(intersection_index, cumulative_variance[intersection_index - 1], f'({intersection_index}, {cumulative_variance[intersection_index - 1]:.2f})', 
        horizontalalignment='left', verticalalignment='bottom')
```