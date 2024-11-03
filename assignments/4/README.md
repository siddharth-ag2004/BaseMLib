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

### Regression
![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.5_optimizer_Adam_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adadelta_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.5_optimizer_Adadelta_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.01_dropout_0.1_optimizer_RMSprop_layers_2_regression.png)

![Loss Curve](./figures/loss_curves_lr_0.001_dropout_0.1_optimizer_Adam_layers_2_regression.png)


## 3.3 Multilabel Hyperparameter Tuning       
![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.5_optimizer_Adam.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.01_dropout_0.5_optimizer_SGD.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.1_optimizer_Adadelta.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.01_dropout_0.1_optimizer_RMSprop.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.5_optimizer_SGD.png)

![Loss Curve](./figures/multilabel_loss_curves_lr_0.001_dropout_0.1_optimizer_Adam.png)


## 4.2.4 CNN Autoencoder Hyperparameter Tuning
<!-- hyperparams = [
    {'learning_rate': 0.001, 'kernel_sizes': [3, 3, 5], 'num_filters': [16, 32, 64]},
    {'learning_rate': 0.0001, 'kernel_sizes': [3, 3, 5], 'num_filters': [32, 64, 128]},
    {'learning_rate': 0.01, 'kernel_sizes': [3, 3, 3], 'num_filters': [8, 16, 32]},
] -->
 <!-- plt.savefig(f'./figures/autoencoder_{param}.png') -->

<!-- autoencoder_{'learning_rate': 0.01, 'kernel_sizes': [3, 3, 3], 'num_filters': [8, 16, 32]}.png -->

![Loss Curve](./figures/autoencoder_{'learning_rate': 0.01, 'kernel_sizes': [3, 3, 3], 'num_filters': [8, 16, 32]}.png)

![Loss Curve](./figures/autoencoder_{'learning_rate': 0.0001, 'kernel_sizes': [3, 3, 5], 'num_filters': [32, 64, 128]}.png)

![Loss Curve](./figures/autoencoder_{'learning_rate': 0.01, 'kernel_sizes': [3, 3, 3], 'num_filters': [8, 16, 32]}.png)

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