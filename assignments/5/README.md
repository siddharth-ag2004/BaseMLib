# 2022101062 
# Siddharth Agarwal
# Assignment 5

# Report

## 2.2

![2.2](./figures/2_generated_data.png)

## 2.3


![2.3](./figures/2_gmm_custom_2.png)

![2.3](./figures/2_gmm_custom_4.png)

### Observations
When GMM is used with k = 2, the clusters are not well separated as it does not capture the true structure if teh data has non-Gaussian shapes. \
When GMM ise used with a higher values of k, the smaller circle forms a more well defined cluster, but outer circle points become separated into different cluster.s 


![2.3](./figures/2_kde.png)

The kde model consistently fits the data as is visible from above plot. \
The kde model is able to capture the true structure of the data as it is non-parametric and does not assume any distribution of the data. \
The smaller circle has ha higher density of points and the outer circle has a lower density of points.

## 3.2

### George
![3.2](./figures/mfcc_1_george.png)
![3.2](./figures/mfcc_2_george.png)

### Nicolas
![3.2](./figures/mfcc_1_nicolas.png)
![3.2](./figures/mfcc_2_nicolas.png)


### Observations
The rows in the heatmap represent time frames.\
So changes along a row represent changes in the sound over time.\
The columns represent mfcc coefficients.\

Each heatmap of a speaker has a unique pattern, indicating a different digit being spoken.\

HMMs can be used to model the sequence of these patterns to recognize the spoken digit.\
This is because identification of spoken digit occurs across time frames and not just at a single time frame.\
Thus changes in time-dependent patterns can be captured and modelled effectively using HMMs.

## 3.3

### Accuracy
Model accuracy on test set: 91.50%

### Custom recording
The model performs poorly on custom recordings.\

| Actual digit | Predicted digit |
|--------------|-----------------|
| 0            | 0               |
| 1            | 3               |
| 2            | 1               |
| 3            | 1               |
| 4            | 4               |
| 5            | 1               |
| 6            | 1               |
| 7            | 0               |
| 8            | 1               |
| 9            | 1               |

### Comparison

The accuracy of the model on custom recordings is 20% (Sometimes even 10%) \
Probable reason could be the quality of sound and the background noises in the custom recordings. \


# Resources

https://librosa.org/doc/main/generated/librosa.feature.mfcc.html