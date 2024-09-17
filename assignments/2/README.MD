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

<br>
<br>
<br>

## Task 4.2 (GMM Clustering)

## Reasoning

<!-- Perform GMM clustering on the give dataset for any number of clusters.
Does the class work? Why? Now perform GMM clustering using the
sklearn GMM class. Does this class work? Why -->

GMM class works and clusters match with the sklearn GMM.

However, certain implementations needed to be changed due to nature of the dataset.

The words.feather dataset is large and thus overflow occurs in calculation of likelihoods. This gives skewed results.
To handle this, the log likelihoods are calculated and then exponentiated to get the likelihoods.

Also due to extremely small values of the covariance matrix determinant, the matrix is being regarded as singular. tO handle this, a small value is added to the diagonal of the covariance matrix.

Thus, the GMM class works well with the dataset, and small differences are observed in values of sklearn and custom GMM.

### AIC Formula

$AIC = 2p - 2ln(L)$
Where p is the number of parameters and L is the likelihood of the model.

### BIC Formula

$BIC = p * ln(n) - 2ln(L)$
Where p is the number of parameters, n is the number of samples and L is the likelihood of the model.

### AIC Plot

![AIC](./figures/gmm_aic.png)

### BIC Plot

![BIC](./figures/gmm_bic.png)

### Optimal k

From the above graphs, the optimal k is observed to be 2 (slightly greater than 1, but less than k > 2).

### Performing GMM on k = 3

![GMM](./figures/gmm_words.png)

#### Clusters

#### Cluster 1

'sing', 'listen', 'rose', 'flame', 'sit', 'knock', 'carrot', 'exit', 'brick', 'fishing', 'bury', 'download', 'forest', 'brush', 'feather', 'eat', 'postcard', 'hard', 'spoon', 'bend', 'fight', 'puppet', 'call', 'fly', 'face', 'climb', 'kneel', 'monkey', 'kiss', 'passport', 'roof', 'catch', 'hit', 'paint', 'far', 'microwave', 'cry', 'notebook', 'run', 'sleep', 'knit', 'cigarette', 'clean', 'feet', 'pear', 'basket', 'sad', 'fruit', 'drink', 'scissor', 'grape', 'laptop', 'door', 'draw', 'calendar', 'badminton', 'pray', 'arrest', 'finger', 'email', 'candle', 'buy', 'bird', 'clock', 'oven', 'bee', 'burn', 'fire', 'close', 'lazy', 'scary', 'hang', 'envelope', 'toothbrush', 'book', 'screwdriver', 'earth', 'fingerprints', 'teaspoon', 'pizza', 'enter', 'television', 'key', 'happy', 'loud', 'love', 'stove', 'knife', 'cook', 'toaster', 'comb', 'cut', 'shoe', 'walk', 'keyboard', 'fork', 'radio', 'paintbrush'

#### Cluster 2

'drive', 'deer', 'panda', 'ape', 'dive', 'helicopter', 'cat', 'needle', 'eraser', 'table', 'smile', 'bear', 'spider', 'bullet', 'shark', 'grass', 'giraffe', 'lizard', 'mug', 'frog', 'gym', 'lake', 'scream', 'selfie', 'stairs', 'rifle', 'cow', 'pencil', 'bed', 'starfish', 'plant', 'dig', 'clap', 'pull', 'van', 'sweater', 'microphone', 'baseball', 'hollow', 'jacket', 'bench', 'sun', 'bucket', 'puppy', 'boat', 'empty', 'peacock', 'fish', 'saturn', 'slide', 'flute', 'chair', 'mouse', 'ladder', 'ant', 'igloo', 'goldfish', 'calculator', 'spiderman', 'pillow', 'angry', 'tree', 'beetle', 'skate', 'hammer', 'snake', 'tattoo', 'length', 'dustbin', 'rain', 'tank', 'airplane', 'ambulance', 'throne', 'swim', 'tent', 'camera', 'zip', 'tomato', 'dragonfly', 'parachute', 'butterfly', 'car', 'sword', 'loudspeaker', 'lantern', 'telephone', 'elephant', 'pant', 'rainy', 'toothpaste', 'basketball', 'wheel', 'bicycle', 'windmill', 'arrow', 'recycle', 'potato', 'crocodile', 'sunny', 'truck', 'suitcase'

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

## Task 5.3

For first 10:

PCA1 | PCA2 | PCA3 | Words
--- | --- | --- | ---
-0.517973 | -0.714361 | -0.225896 | 'drive'
-1.302546 | -0.639026 | 0.020351 | 'sing'
1.593947 | 0.542702 | -1.765266 | 'deer'
2.388648 | 2.314914 | -0.754222 | 'panda'
0.472444 | 2.269135 | -0.736597 | 'ape'
-3.558935 | -0.229208 | 0.317317 | 'listen'
-0.022160 | 0.217029 | -0.678873 | 'rose'
-0.750157 | -0.495524 | -0.906068 | 'dive'
-2.737331 | -0.208850 | -0.715095 | 'flame'
1.474070 | 0.200520 | -0.362102 | 'helicopter'


Observing above table, the first column could be thought of as representing locomotion (movement) as the words like 
panda, ape, deer, helicopter have positive values.
Similiarly in the second column, the positive values occur on the same words as those in the first column.
However no clear pattern can be derived as the values are a linear combination of the original features.

Also looking at 2d graph, the clusters are not clearly separable, but an estimate of k = 4 clusters can be made.

Therefore $k2$ = 4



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

#### Cluster 1

'deer', 'panda', 'helicopter', 'eraser', 'table', 'carrot', 'fishing', 'grass', 'giraffe', 'forest', 'mug', 'frog', 'gym', 'lake', 'passport', 'roof', 'cow', 'pencil', 'bed', 'plant', 'microwave', 'knit', 'van', 'sweater', 'microphone', 'jacket', 'bench', 'sun', 'boat', 'pear', 'peacock', 'saturn', 'flute', 'fruit', 'grape', 'laptop', 'badminton', 'candle', 'ant', 'igloo', 'goldfish', 'oven', 'pillow', 'tree', 'beetle', 'envelope', 'toothbrush', 'screwdriver', 'teaspoon', 'length', 'rain', 'tank', 'ambulance', 'television', 'throne', 'tent', 'tomato', 'dragonfly', 'parachute', 'car', 'lantern', 'elephant', 'pant', 'stove', 'rainy', 'toothpaste', 'arrow', 'toaster', 'comb', 'crocodile', 'fork', 'suitcase', 'paintbrush'

#### Cluster 2

'listen', 'dive', 'flame', 'sit', 'knock', 'exit', 'brick', 'bullet', 'bury', 'download', 'lizard', 'postcard', 'hard', 'spoon', 'bend', 'fight', 'fly', 'climb', 'scream', 'stairs', 'catch', 'hit', 'far', 'dig', 'cry', 'run', 'pull', 'hollow', 'clean', 'slide', 'arrest', 'email', 'buy', 'bird', 'burn', 'fire', 'close', 'lazy', 'scary', 'hang', 'skate', 'hammer', 'snake', 'airplane', 'enter', 'key', 'zip', 'sword', 'loud', 'knife', 'recycle', 'cut', 'walk', 'keyboard'

#### Cluster 3

'sing', 'ape', 'rose', 'cat', 'smile', 'brush', 'eat', 'puppet', 'call', 'face', 'kiss', 'selfie', 'rifle', 'paint', 'notebook', 'clap', 'sleep', 'cigarette', 'baseball', 'puppy', 'sad', 'empty', 'fish', 'drink', 'draw', 'calendar', 'pray', 'finger', 'calculator', 'angry', 'book', 'tattoo', 'earth', 'pizza', 'swim', 'camera', 'happy', 'telephone', 'love', 'cook', 'potato', 'sunny', 'radio'

#### Cluster 4

'drive', 'needle', 'bear', 'spider', 'shark', 'feather', 'kneel', 'monkey', 'starfish', 'bucket', 'feet', 'basket', 'scissor', 'door', 'chair', 'mouse', 'ladder', 'clock', 'spiderman', 'bee', 'fingerprints', 'dustbin', 'butterfly', 'loudspeaker', 'basketball', 'wheel', 'bicycle', 'windmill', 'shoe', 'truck'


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


#### Cluster 1

'ape', 'rose', 'helicopter', 'sit', 'cat', 'spider', 'eat', 'fly', 'gym', 'roof', 'cow', 'bed', 'starfish', 'dig', 'run', 'clap', 'van', 'sun', 'sad', 'ant', 'buy', 'goldfish', 'bee', 'angry', 'ambulance', 'camera', 'tomato', 'parachute', 'car', 'lantern', 'pant', 'windmill', 'crocodile', 'sunny'

#### Cluster 2

'panda', 'needle', 'eraser', 'bullet', 'brush', 'mug', 'stairs', 'rifle', 'pencil', 'paint', 'pull', 'knit', 'sweater', 'cigarette', 'microphone', 'bench', 'laptop', 'draw', 'calendar', 'chair', 'finger', 'calculator', 'envelope', 'hammer', 'screwdriver', 'tattoo', 'television', 'elephant', 'fork', 'radio', 'paintbrush'

#### Cluster 3

drive', 'sing', 'listen', 'dive', 'flame', 'table', 'exit', 'fishing', 'smile', 'download', 'postcard', 'hard', 'fight', 'lake', 'climb', 'scream', 'kiss', 'selfie', 'catch', 'hit', 'cry', 'notebook', 'sleep', 'baseball', 'hollow', 'bucket', 'puppy', 'clean', 'boat', 'basket', 'fish', 'slide', 'drink', 'badminton', 'pray', 'spiderman', 'burn', 'fire', 'skate', 'book', 'dustbin', 'tank', 'airplane', 'pizza', 'enter', 'key', 'swim', 'happy', 'loud', 'love', 'knife', 'basketball', 'wheel', 'bicycle', 'recycle', 'shoe', 'walk', 'keyboard', 'truck', 'suitcase'

#### Cluster 4

knock', 'carrot', 'brick', 'bury', 'lizard', 'feather', 'bend', 'call', 'kneel', 'feet', 'empty', 'flute', 'scissor', 'ladder', 'arrest', 'candle', 'clock', 'pillow', 'close', 'lazy', 'scary', 'hang', 'toothbrush', 'snake', 'earth', 'length', 'tent', 'zip', 'sword', 'loudspeaker', 'telephone', 'toothpaste', 'comb', 'cut'

#### Cluster 5

'deer', 'bear', 'shark', 'grass', 'giraffe', 'forest', 'spoon', 'frog', 'puppet', 'face', 'monkey', 'passport', 'plant', 'far', 'microwave', 'jacket', 'pear', 'peacock', 'saturn', 'fruit', 'grape', 'door', 'mouse', 'email', 'igloo', 'bird', 'oven', 'tree', 'beetle', 'fingerprints', 'teaspoon', 'rain', 'throne', 'dragonfly', 'butterfly', 'stove', 'rainy', 'cook', 'arrow', 'toaster', 'potato'

<br>
<br>
<br>

## Task 7.1 (KMC Analysis)

### $kmeans1 = 6$

#### Cluster 1
'drive' 'sing' 'listen' 'dive' 'flame' 'knock' 'exit' 'brick' 'smile' 'bullet' 'bury' 'download' 'hard' 'bend' 'fight' 'call' 'fly' 'face' 'kneel' 'scream' 'kiss' 'selfie' 'catch' 'hit' 'paint' 'far' 'cry' 'notebook' 'sleep' 'baseball' 'hollow' 'clean' 'basket' 'empty' 'slide' 'drink' 'draw' 'pray' 'arrest' 'email' 'buy' 'burn' 'fire' 'close' 'angry' 'lazy' 'scary' 'hang' 'skate' 'hammer' 'book' 'tattoo' 'earth' 'fingerprints' 'tank' 'enter' 'key' 'swim' 'happy' 'loud' 'love' 'cook' 'basketball' 'arrow' 'recycle' 'cut' 'shoe' 'walk' 'sunny'


Large cluster focuses on verbs and adjectives

#### Cluster 2
'eraser' 'carrot' 'brush' 'feather' 'spoon' 'pencil' 'knit' 'sweater' 'cigarette' 'pear' 'peacock' 'flute' 'scissor' 'badminton' 'finger' 'toothbrush' 'screwdriver' 'teaspoon' 'length' 'sword' 'knife' 'toothpaste' 'comb' 'fork' 'paintbrush'

Focuses mainly on objects which are handheld.

#### Cluster 3
'deer' 'rose' 'needle' 'fishing' 'bear' 'spider' 'shark' 'grass' 'giraffe' 'forest' 'lizard' 'frog' 'puppet' 'lake' 'climb' 'monkey' 'roof' 'stairs' 'starfish' 'plant' 'bucket' 'puppy' 'feet' 'fish' 'saturn' 'fruit' 'grape' 'door' 'mouse' 'ladder' 'candle' 'igloo' 'goldfish' 'bird' 'spiderman' 'tree' 'beetle' 'snake' 'dustbin' 'rain' 'airplane' 'pizza' 'dragonfly' 'parachute' 'butterfly' 'lantern' 'elephant' 'rainy' 'wheel' 'bicycle' 'windmill' 'crocodile'

Focuses on animals and nature.

#### Cluster 4
'panda' 'ape' 'sit' 'cat' 'eat' 'cow' 'dig' 'run' 'clap' 'pull' 'van' 'sun' 'sad' 'ant' 'bee' 'zip' 'tomato' 'pant' 'potato'

No common link observable.

#### Cluster 5
'postcard' 'calendar' 'envelope'

Very small cluster.

#### Cluster 6
'helicopter' 'table' 'mug' 'gym' 'passport' 'rifle' 'bed' 'microwave' 'microphone' 'jacket' 'bench' 'boat' 'laptop' 'chair' 'clock' 'oven' 'calculator' 'pillow' 'ambulance' 'television' 'throne' 'tent' 'camera' 'car' 'loudspeaker' 'telephone' 'stove' 'toaster' 'keyboard' 'radio' 'truck' 'suitcase'

Focuses on household items largely.

### $k2 = 4$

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

Large cluster with diverse objects

#### Cluster 2
'drive' 'sing' 'listen' 'dive' 'flame' 'sit' 'knock' 'exit' 'smile'
 'bury' 'download' 'eat' 'postcard' 'hard' 'spoon' 'bend' 'fight' 'puppet'
 'call' 'fly' 'face' 'climb' 'kneel' 'monkey' 'kiss' 'passport' 'roof'
 'catch' 'hit' 'paint' 'far' 'microwave' 'cry' 'notebook' 'run' 'sleep'
 'knit' 'cigarette' 'clean' 'feet' 'pear' 'basket' 'sad' 'fruit' 'drink'
 'scissor' 'grape' 'laptop' 'door' 'draw' 'calendar' 'badminton' 'pray'
 'arrest' 'finger' 'email' 'candle' 'buy' 'bird' 'clock' 'oven' 'bee'
 'burn' 'fire' 'close' 'lazy' 'scary' 'hang' 'envelope' 'toothbrush'
 'book' 'screwdriver' 'earth' 'fingerprints' 'teaspoon' 'pizza' 'enter'
 'television' 'key' 'happy' 'loud' 'love' 'stove' 'knife' 'cook' 'toaster'
 'comb' 'shoe' 'walk' 'keyboard' 'fork' 'radio' 'paintbrush'

Some verbs, but no largely common link.

#### Cluster 3
'deer' 'panda' 'ape' 'helicopter' 'cat' 'bear' 'shark' 'giraffe' 'lizard'
 'frog' 'gym' 'monkey' 'rifle' 'cow' 'pencil' 'bed' 'starfish' 'plant'
 'dig' 'clap' 'pull' 'van' 'sun' 'feet' 'pear' 'peacock' 'fish' 'saturn'
 'slide' 'flute' 'chair' 'mouse' 'ladder' 'ant' 'igloo' 'goldfish' 'bird'
 'spiderman' 'tree' 'beetle' 'snake' 'dustbin' 'rain' 'tank' 'airplane'
 'ambulance' 'throne' 'swim' 'tent' 'camera' 'zip' 'tomato' 'dragonfly'
 'parachute' 'butterfly' 'car' 'sword' 'loudspeaker' 'lantern' 'elephant'
 'pant' 'rainy' 'toothpaste' 'basketball' 'wheel' 'bicycle' 'windmill'
 'arrow' 'recycle' 'potato' 'crocodile' 'sunny' 'truck' 'suitcase'

Focuses on animals and nature.

#### Cluster 4
'panda' 'ape' 'sit' 'cat' 'eat' 'cow' 'dig' 'run' 'clap' 'pull' 'van'
 'sun' 'sad' 'ant' 'bee' 'zip' 'tomato' 'pant' 'potato'

No common link observable.


### $kmeans3 = 8$

#### Cluster 1
'deer' 'panda' 'ape' 'cat' 'bear' 'spider' 'giraffe' 'lizard' 'frog'
 'fly' 'monkey' 'cow' 'mouse' 'ant' 'bird' 'spiderman' 'bee' 'beetle'
 'snake' 'airplane' 'dragonfly' 'butterfly' 'elephant' 'crocodile'

Focuses on animals and nature.

#### Cluster 2
'needle' 'table' 'stairs' 'bench' 'chair' 'ladder' 'clock' 'throne'
 'wheel' 'windmill' 'comb'

Furniture and structures.

#### Cluster 3, 4, 5, 6, 7, 8
Random objects with no common link observable.

### Best k

According to my observations, $kmeans1$ = 6 is the best k as it has the most meaningful clusters.
<br>
There is a good balance between the separation of clusters and the meaningfulness of the clusters, making it the most interpretable.

Therefore $k_{kmeans} = 6$
<br>
<br>

## Task 7.2 (GMM Analysis)

### $kgmm1 = 2$

#### Cluster 1, 2
Clusters too large and diverse to be meaningful.

### $k2 = 4$

#### Cluster 1
'deer', 'panda', 'helicopter', 'eraser', 'table', 'carrot', 'fishing', 'grass', 'giraffe', 'forest', 'mug', 'frog', 'gym', 'lake', 'passport', 'roof', 'cow', 'pencil', 'bed', 'plant', 'microwave', 'knit', 'van', 'sweater', 'microphone', 'jacket', 'bench', 'sun', 'boat', 'pear', 'peacock', 'saturn', 'flute', 'fruit', 'grape', 'laptop', 'badminton', 'candle', 'ant', 'igloo', 'goldfish', 'oven', 'pillow', 'tree', 'beetle', 'envelope', 'toothbrush', 'screwdriver', 'teaspoon', 'length', 'rain', 'tank', 'ambulance', 'television', 'throne', 'tent', 'tomato', 'dragonfly', 'parachute', 'car', 'lantern', 'elephant', 'pant', 'stove', 'rainy', 'toothpaste', 'arrow', 'toaster', 'comb', 'crocodile', 'fork', 'suitcase', 'paintbrush'

Focuses on animals and nature.

#### Cluster 2,4

No common link observable.

#### Cluster 3
'sing', 'ape', 'rose', 'cat', 'smile', 'brush', 'eat', 'puppet', 'call', 'face', 'kiss', 'selfie', 'rifle', 'paint', 'notebook', 'clap', 'sleep', 'cigarette', 'baseball', 'puppy', 'sad', 'empty', 'fish', 'drink', 'draw', 'calendar', 'pray', 'finger', 'calculator', 'angry', 'book', 'tattoo', 'earth', 'pizza', 'swim', 'camera', 'happy', 'telephone', 'love', 'cook', 'potato', 'sunny', 'radio'

Few emotions and verbs


### $kgmm3 = 5$

#### Cluster 1
'ape', 'rose', 'helicopter', 'sit', 'cat', 'spider', 'eat', 'fly', 'gym', 'roof', 'cow', 'bed', 'starfish', 'dig', 'run', 'clap', 'van', 'sun', 'sad', 'ant', 'buy', 'goldfish', 'bee', 'angry', 'ambulance', 'camera', 'tomato', 'parachute', 'car', 'lantern', 'pant', 'windmill', 'crocodile', 'sunny'

Animals and vehicles.

#### Cluster 2
'panda', 'needle', 'eraser', 'bullet', 'brush', 'mug', 'stairs', 'rifle', 'pencil', 'paint', 'pull', 'knit', 'sweater', 'cigarette', 'microphone', 'bench', 'laptop', 'draw', 'calendar', 'chair', 'finger', 'calculator', 'envelope', 'hammer', 'screwdriver', 'tattoo', 'television', 'elephant', 'fork', 'radio', 'paintbrush'

Objects which are handheld.

#### Cluster 3, 4

No common link observable.

#### Cluster 5
'deer', 'bear', 'shark', 'grass', 'giraffe', 'forest', 'spoon', 'frog', 'puppet', 'face', 'monkey', 'passport', 'plant', 'far', 'microwave', 'jacket', 'pear', 'peacock', 'saturn', 'fruit', 'grape', 'door', 'mouse', 'email', 'igloo', 'bird', 'oven', 'tree', 'beetle', 'fingerprints', 'teaspoon', 'rain', 'throne', 'dragonfly', 'butterfly', 'stove', 'rainy', 'cook', 'arrow', 'toaster', 'potato'

Animals and nature.

### Best k

According to my observations, $kgmm3$ = 5 due to same reasons as in KMC.

Therefore $k_{gmm} = 5$

<br>

## Task 7.3 (KMC vs GMM)

While GMM has mostly similar sized clusters, and KMC has clusters of varying sizes, KMC is more interpretable as the clusters are more meaningful and have a better balance between separation and meaningfulness. 

Both have their own disadvantages:
- Cluster 5, 6 in KMC are small and do not have any much common link observable.
- Cluster 3, 4 in GMM are large and diverse. Also cluster 1 in GMM has animals and vehicles both which are ideally not related.

However, according to me, KMC is better as the remaining clusters have greater separation and more coherence than GMM clusters overall.

## Task 8.2

### Dendogram Plots

#### Single Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_single_euclidean.png)

##### Cosine

![Dendogram](./figures/dendrogram_single_cosine.png)

##### Minkowski

![Dendogram](./figures/dendrogram_single_minkowski.png)

#### Complete Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_complete_euclidean.png)

##### Cosine

![Dendogram](./figures/dendrogram_complete_cosine.png)

##### Minkowski

![Dendogram](./figures/dendrogram_complete_minkowski.png)

#### Average Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_average_euclidean.png)

##### Cosine

![Dendogram](./figures/dendrogram_average_cosine.png)

##### Minkowski

![Dendogram](./figures/dendrogram_average_minkowski.png)

#### Centroid Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_centroid_euclidean.png)

#### Ward Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_ward_euclidean.png)

#### Median Linkage

##### Euclidean

![Dendogram](./figures/dendrogram_median_euclidean.png)


### Observations (Best {Linkage, Metric} pair)

The horizontal length of branches in a dendrogram represents the distance or dissimilarity between the clusters that are being merged. Shorter horizontal branches at lower levels of the dendrogram indicate that the clusters being merged are relatively similar.

The height of a merge in the dendrogram indicates the dissimilarity or distance between clusters at the point of merging. Higher vertical distances mean that the clusters being merged are more dissimilar.

Ward’s method tends to produce shorter branches at lower levels and larger jumps in height at the top, indicating that it merges clusters that are relatively similar early on and only merges more dissimilar clusters at higher levels. This results in clusters that are more coherent and meaningful.

### Compare {Ward, Euclidean} Clusters with GMM

### Clusters

#### Cluster 1:
'sing', 'listen', 'dive', 'flame', 'knock', 'exit', 'brick', 'smile', 'bury', 'download', 'hard', 'bend', 'fight', 'face', 'scream', 'kiss', 'selfie', 'catch', 'hit', 'paint', 'far', 'cry', 'sleep', 'hollow', 'clean', 'sad', 'empty', 'slide', 'drink', 'door', 'draw', 'pray', 'arrest', 'buy', 'burn', 'fire', 'close', 'angry', 'lazy', 'scary', 'hang', 'tattoo', 'earth', 'enter', 'key', 'swim', 'happy', 'loud', 'love', 'cook', 'cut'

#### Cluster 2:
'deer', 'spider', 'shark', 'giraffe', 'lizard', 'feather', 'frog', 'fly', 'starfish', 'peacock', 'fish', 'ant', 'goldfish', 'bird', 'spiderman', 'bee', 'beetle', 'snake', 'dragonfly', 'butterfly', 'crocodile'

#### Cluster 3:
'panda', 'ape', 'sit', 'cat', 'eraser', 'carrot', 'bear', 'grass', 'forest', 'eat', 'puppet', 'gym', 'kneel', 'monkey', 'cow', 'pencil', 'plant', 'dig', 'run', 'clap', 'pull', 'sun', 'puppy', 'feet', 'pear', 'fruit', 'grape', 'finger', 'tree', 'fingerprints', 'rain', 'zip', 'tomato', 'elephant', 'pant', 'rainy', 'potato', 'shoe', 'sunny'

#### Cluster 4:
'brush', 'spoon', 'scissor', 'hammer', 'toothbrush', 'screwdriver', 'teaspoon', 'length', 'sword', 'knife', 'toothpaste', 'comb', 'fork', 'paintbrush'

#### Cluster 5:
'postcard', 'call', 'passport', 'microwave', 'notebook', 'microphone', 'laptop', 'calendar', 'email', 'oven', 'calculator', 'envelope', 'book', 'dustbin', 'television', 'camera', 'loudspeaker', 'telephone', 'stove', 'recycle', 'toaster', 'keyboard', 'radio', 'suitcase'

#### Cluster 6:
'drive', 'rose', 'helicopter', 'needle', 'table', 'fishing', 'bullet', 'mug', 'lake', 'climb', 'roof', 'stairs', 'rifle', 'bed', 'knit', 'van', 'sweater', 'cigarette', 'baseball', 'jacket', 'bench', 'bucket', 'boat', 'basket', 'saturn', 'flute', 'badminton', 'chair', 'mouse', 'ladder', 'candle', 'igloo', 'clock', 'pillow', 'skate', 'tank', 'airplane', 'ambulance', 'pizza', 'throne', 'tent', 'parachute', 'car', 'lantern', 'basketball', 'wheel', 'bicycle', 'windmill', 'arrow', 'walk', 'truck'


The clusters are dissimilar from those observed in KMC. They are more coherent and have more intercluster similarity, and distinction between clusters is more clear.


### Compare {Ward, Euclidean} Clusters with GMM

### Clusters

#### Cluster 1:
'sing', 'listen', 'dive', 'flame', 'knock', 'exit', 'brick', 'smile', 'bury', 'download', 'hard', 'bend', 'fight', 'face', 'scream', 'kiss', 'selfie', 'catch', 'hit', 'paint', 'far', 'cry', 'sleep', 'hollow', 'clean', 'sad', 'empty', 'slide', 'drink', 'door', 'draw', 'pray', 'arrest', 'buy', 'burn', 'fire', 'close', 'angry', 'lazy', 'scary', 'hang', 'tattoo', 'earth', 'enter', 'key', 'swim', 'happy', 'loud', 'love', 'cook', 'cut'

#### Cluster 2:
'deer', 'spider', 'shark', 'giraffe', 'lizard', 'feather', 'frog', 'fly', 'starfish', 'peacock', 'fish', 'ant', 'goldfish', 'bird', 'spiderman', 'bee', 'beetle', 'snake', 'dragonfly', 'butterfly', 'crocodile'

#### Cluster 3:
'panda', 'ape', 'sit', 'cat', 'eraser', 'carrot', 'bear', 'grass', 'forest', 'eat', 'puppet', 'gym', 'kneel', 'monkey', 'cow', 'pencil', 'plant', 'dig', 'run', 'clap', 'pull', 'sun', 'puppy', 'feet', 'pear', 'fruit', 'grape', 'finger', 'tree', 'fingerprints', 'rain', 'zip', 'tomato', 'elephant', 'pant', 'rainy', 'potato', 'shoe', 'sunny'

#### Cluster 4:
'brush', 'spoon', 'scissor', 'hammer', 'toothbrush', 'screwdriver', 'teaspoon', 'length', 'sword', 'knife', 'toothpaste', 'comb', 'fork', 'paintbrush'

#### Cluster 5:
'drive', 'rose', 'helicopter', 'needle', 'table', 'fishing', 'bullet', 'mug', 'postcard', 'call', 'lake', 'climb', 'passport', 'roof', 'stairs', 'rifle', 'bed', 'microwave', 'notebook', 'knit', 'van', 'sweater', 'cigarette', 'microphone', 'baseball', 'jacket', 'bench', 'bucket', 'boat', 'basket', 'saturn', 'flute', 'laptop', 'calendar', 'badminton', 'chair', 'mouse', 'ladder', 'email', 'candle', 'igloo', 'clock', 'oven', 'calculator', 'pillow', 'envelope', 'skate', 'book', 'dustbin', 'tank', 'airplane', 'ambulance', 'pizza', 'television', 'throne', 'tent', 'camera', 'parachute', 'car', 'loudspeaker', 'lantern', 'telephone', 'stove', 'basketball', 'wheel', 'bicycle', 'windmill', 'arrow', 'recycle', 'toaster', 'walk', 'keyboard', 'radio', 'truck', 'suitcase'

Comparing with GMM, it can be observed that the clusters are different and clustering is much better.

One cluster contains ONLY animals, one contains verbs, one contains objects, and one contains household items. These similarities are not observed in GMM clusters.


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

- ChatGPT generated below code to print clusters found through GMM
```python
def print_clusters(self):
        memberships = self.getMembership()

        cluster_assignments = np.argmax(memberships, axis=1)
        clusters = [[] for _ in range(self.k)]
        for idx, cluster in enumerate(cluster_assignments):
                clusters[cluster].append(self.y[idx])

        for i in range(self.k):
                print(f"Cluster {i}: {clusters[i]}")
```

- Below heirarchial code generated by Chatgpt
```python
def matrix_linkage_method(x):
    methods = ['single', 'complete', 'average', 'centroid', 'ward', 'median']
    metrics = ['euclidean', 'cosine', 'minkowski']

    for method in methods:
        if method in ['centroid', 'ward', 'median']:
            linkage_matrix = get_linkage(x, method, 'euclidean')
            plot_dendogram(linkage_matrix, method, 'euclidean')
        else:
            for metric in metrics:
                linkage_matrix = get_linkage(x, method, metric)
                plot_dendogram(linkage_matrix, method, metric)
```

- Below code generated by ChatGPT for checkPCA
https://chatgpt.com/share/66e9b5c2-a3c8-8010-b955-cf5d7f5d043f
```python
def checkPCA(self):
        inverse_transformed_data = np.dot(self.transformed_data, self.principal_components.T)
        inverse_transformed_data += np.mean(self.x, axis=0)
        return np.all(np.abs(self.x - inverse_transformed_data) < 2)
```

- Below code to PRINT heiraarchial clusters generated by ChatGPT
```python
print(f'Clusters for k={k}:')
    unique_clusters = np.unique(clusters)
    cluster_words = {cluster: [] for cluster in unique_clusters}
    
    for index, cluster in enumerate(clusters):
        cluster_words[cluster].append(words[index])
    
    for cluster, words_list in cluster_words.items():
        print(f'Cluster {cluster}:')
        print(f'  Words: {words_list}')
        print(f'  Number of samples: {len(words_list)}')
    print()
```