# 2022101062

# Assignment 4

## 2.3 Hyperparameter Tuning



### Classification
![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.5_optimizer_Adam_layers_2_classification.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.5_optimizer_SGD_layers_2_classification.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adadelta_layers_2_classification.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.1_optimizer_RMSprop_layers_2_classification.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.5_optimizer_SGD_layers_2_classification.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adam_layers_2_classification.png)

#### Best Model
The best model was found to be the one with the following hyperparameters:

| Hyperparameter | Value |
|----------------|-------|
| Learning Rate  | 0.001 |
| Dropout        | 0.1   |
| Optimizer      | Adam  |
| Layers         | 2     |
| Batch Size     | 64    |

Accuracy: : 1.0 on both validation and test set


### Regression
![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.5_optimizer_Adam_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adadelta_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.5_optimizer_Adadelta_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.1_optimizer_RMSprop_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adam_layers_2_regression.png)

#### Best Model
The best model was found to be the one with the following hyperparameters:

| Hyperparameter | Value |
|----------------|-------|
| Learning Rate  | 0.001 |
| Dropout        | 0.5   |
| Optimizer      | Adam  |
| Layers         | 2     |
| Batch Size     | 64    |

Accuracy: : 0.9926 on test set and 0.9923 on validation set



## 3.3 Multilabel Hyperparameter Tuning       
![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.5_optimizer_Adam.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.01_dropout_0.5_optimizer_SGD.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.1_optimizer_Adadelta.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.01_dropout_0.1_optimizer_RMSprop.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.5_optimizer_SGD.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.1_optimizer_Adam.png)

#### Best Model
The best model was found to be the one with the following hyperparameters:


| Hyperparameter | Value |
|----------------|-------|
| Learning Rate  | 0.001 |
| Dropout        | 0.1   |
| Optimizer      | Adadelta  |
| Layers         | 3     |
| Batch Size     | 64    |

Training Accuracy: 0.6920
Validation Accuracy: 0.1574
Test Accuracy: 0.1602

##### Note
Due to slow convergence and laptop issues, the model was trained for 50 epochs only.

## 4.2.4 CNN Autoencoder Hyperparameter Tuning

![Loss Curve](./figures/a1.png)

![Loss Curve](./figures/a2.png)

![Loss Curve](./figures/a3.png)

#### Best Model
The best model was found to be the one with the following hyperparameters:

| Hyperparameter | Value |
|----------------|-------|
| Learning Rate  | 0.01  |
| Kernel Sizes   | 3, 3, 3  |
| Filters        | 8, 16, 32  |

Loss : 0.037



# Resources

- Used Chatgpt to generate  below code:
https://chatgpt.com/share/67160223-1db8-8010-b2a3-27263e098c97
```python
def load_mnist_data(data_dir='../../data/external/double_mnist'):
    split_dirs = ['train', 'val', 'test']
    dataframes = {'train': None, 'val': None, 'test': None}
    
    for split in split_dirs:
        split_path = os.path.join(data_dir, split)
        images = []
        labels = []
        
        for label in os.listdir(split_path):
            label_folder = os.path.join(split_path, label)
            for image_file in os.listdir(label_folder):
                image_path = os.path.join(label_folder, image_file)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if image is not None:
                    images.append(image)
                    labels.append(label)  

        dataframes[split] = pd.DataFrame({'Image': images, 'Label': labels})

    return dataframes['train'], dataframes['val'], dataframes['test']
```

- Used copilot and stackoverflow to generate below code:
https://stackoverflow.com/questions/65138643/examples-or-explanations-of-pytorch-dataloaders
```python
def __getitem__(self, idx):
    row = self.df.iloc[idx]
    image = row['Image']
    label = row['Label']
    
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
    label = torch.tensor(label, dtype=torch.long) 
    
    return image, label
```
- https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html

- CNN code both multilabel, autoencoder classification is helped to be written by Copilot