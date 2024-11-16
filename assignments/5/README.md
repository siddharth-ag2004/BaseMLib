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
The figure cooincides with sklearn's GMM implementation. \
The reason for this is that the dataset I have created has uniform density and sharp separations, so the GMM model is able to fit the data well. \
Had the dataset been generated using a process where the data points follow Gaussian distributions within each cluster, with smooth transitions and overlapping regions rather than uniform densities and sharp separations, the GMM model would have been better suited to fit the data and produce well-defined clusters that align more closely with the true structure. 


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


## 4.1.1

### SEQUENCES AND COUNTS REPORT

Sequence: [1, 1, 0, 1, 1, 0, 0, 0, 1, 1], Count: 6.0
Sequence: [1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0], Count: 10
Sequence: [0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1], Count: 6
Sequence: [1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1], Count: 7
Sequence: [0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], Count: 5

## 4.1.3

| Epoch | Validation MAE |
|-------|----------------|
| 1     | 0.4840         |
| 2     | 0.1852         |
| 3     | 0.2120         |
| 4     | 0.1694         |
| 5     | 0.2179         |
| 6     | 0.1619         |
| 7     | 0.1733         |
| 8     | 0.1328         |
| 9     | 0.1488         |
| 10    | 0.1268         |

![4.1.3](./figures/generalization.png)

![4.1.3](./figures/random_baseline.png)


### Observations
The random baseline model has a mae which can be probabilistically calculated.
For example, at lenghth 1, 1 occurs half the time and 0 occurs half the time. So the mae is 0.5.\
For my model, , for 0 to 15, there is not much change in the mae, and its value is very low as the model has been trained on those lengths.
For lengths greater than 15, the mae increases as the model has not been trained on those lengths.\
The model has a lower mae than the random baseline model, indicating that the model is learning the sequence patterns.\

## 4.2.1

### Dataser Samples
![4.2](../../data/external/ocr/5_radulate.png)
![4.2](../../data/external/ocr/16_ostology.png)

## 4.2.3

| Epoch | Validation Loss | Avg Char Accuracy | Predicted(Example) | True(Example) | Predicted(Example) | True(Example) |
|-------|-----------------|-------------------|--------------------|---------------|--------------------|---------------|
| 1     | 0.0075          | 0.1260            | pneeoooiiii        | epithetically |      iieeee        |    stance     |
| 2     | 0.0059          | 0.2520            | saaattlltllly      | epithetically |      steeee        |    stance     |
| 3     | 0.0035          | 0.5368            | eulieettially      | epithetically |      stenee        |    stance     |
| 4     | 0.0017          | 0.7986            | erfthetically      | epithetically |      stanee        |    stance     |
| 5     | 0.0011          | 0.8788            | epttheticclly      | epithetically |      stance        |    stance     |


#### Random Baseline Accuracy
Accuracy = 0.19
Above is expected as the random baseline model is randomly predicting lowercase and uppercase letters.\
So the accuracy is 1/52 = 0.019


## Note
Certain datasets not pushed to github due to size constraints.\
Example:
voice
ocr


# Resources

- https://librosa.org/doc/main/generated/librosa.feature.mfcc.html

- KDE plotting code written by Copilot

- Below code written by Chatgpt
```python
for i, point in enumerate(x):
            distances = (self.data - point) / self.bandwidth
            kernel_values = self._kernel_function(np.linalg.norm(distances, axis=1))
            densities[i] = np.sum(kernel_values) / (n * self.bandwidth ** d)
```

- Below code written by Chatgpt
```python
def render_text_image(word, image_size=(256, 64), font_size=32):
        image = Image.new("RGB", image_size, "white")
        draw = ImageDraw.Draw(image)
        # font = ImageFont.truetype("arial.ttf", font_size)  # Adjust font if necessary
        font = ImageFont.load_default()
        # text_width, text_height = draw.textsize(word, font=font)
        text_bbox = draw.textbbox((0, 0), word, font=font)
        text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
        position = ((image_size[0] - text_width) // 2, (image_size[1] - text_height) // 2)
        draw.text(position, word, fill="black", font=font)
        return image
```

- Below hmm code written by Copilot
```python
train_features = {i: [] for i in range(num_digits)}
test_features = {i: [] for i in range(num_digits)}

for digit in range(num_digits):
    train_idx, test_idx = train_test_split(range(len(digit_features[digit])),test_size=0.2,random_state=42)

    train_features[digit] = [digit_features[digit][i] for i in range(len(digit_features[digit])) if i in train_idx]
    test_features[digit] = [digit_features[digit][i] for i in range(len(digit_features[digit])) if i in test_idx]

for digit in range(num_digits):
    features = [mfcc for mfcc in train_features[digit]]
    digit_models[digit] = train_hmm_for_digit(features)
```

- Below code written by Chatgpt
```python
def extract_mfcc(file_path, n_mfcc=13):
        try:
            y, sr = librosa.load(file_path, sr=None) 
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            return mfcc.T
        except Exception as e:
            print(f"Warning: Could not process {file_path}. Error: {e}")
            return None
```

- Below code written by Copilot
```python
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=32, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=collate_fn)
```

- Chat gpt used for warning and error correction (especially in RNN)

- bits count model architecture and ocr model architecture written majorly by Chatgpt
```python
def __init__(self, num_classes=53, hidden_dim=256):
        super(OCRModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.flatten = nn.Flatten(start_dim=1)
        self.fc = nn.Linear(128 * 32 * 8, hidden_dim)
        self.rnn = nn.RNN(hidden_dim, hidden_dim, batch_first=True, dropout=0.2)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.flatten(self.encoder(x))
        x = self.fc(x).unsqueeze(1).repeat(1, 24, 1)
        rnn_out, _ = self.rnn(x)
        rnn_out = self.layer_norm(rnn_out)
        logits = self.fc_out(rnn_out)  
        return logits.permute(0, 2, 1) 
```







