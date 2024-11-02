# 2022101062

# Assignment 4

## 2.3 Hyperparameter Tuning

<!-- {'lr': 0.001, 'optimiser': 'Adam', 'dropoutrate': 0.5},
        {'lr': 0.01, 'optimiser': 'SGD', 'dropoutrate': 0.5},
        {'lr': 0.001, 'optimiser': 'Adadelta', 'dropoutrate': 0.1},
        {'lr': 0.01, 'optimiser': 'RMSprop', 'dropoutrate': 0.1},
        {'lr': 0.001, 'optimiser': 'SGD', 'dropoutrate': 0.5},
        {'lr': 0.01, 'optimiser': 'Adam', 'dropoutrate': 0.1} -->

<!-- Best hyperparameters: (0.001, 0.1, 'Adam'), Validation Loss: 0.00020918368844495165 -->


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