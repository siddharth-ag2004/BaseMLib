import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm
import string

class OCRDataset(Dataset):
    def __init__(self, image_paths, labels, num_classes=63):
        self.image_paths = image_paths
        self.labels = labels
        self.num_classes = num_classes
        self.char2idx = self.create_char_map()
    
    def create_char_map(self):
        chars = list(string.ascii_lowercase) + list(string.ascii_uppercase) + ['-']
        return dict(zip(chars, range(len(chars))))
    
    def encode_label(self, label):
        cur_label = label + '-' * (24 - len(label))  
        encoded_label = torch.tensor([self.char2idx[char] for char in cur_label[:24]])
        return encoded_label

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('L')
        image = torch.tensor(np.array(image), dtype=torch.float32).unsqueeze(0) / 255.0
        label = self.encode_label(self.labels[idx])
        return image, label


class OCRModel(nn.Module):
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

def decode_label(indices, char_map):
    idx_to_char = {v: k for k, v in char_map.items()}
    decoded = ""
    for idx in indices:
        idx = idx.item() 
        # if idx == 0: 
        #     break
        decoded += idx_to_char[idx]
    return decoded


def train_model():
    image_dir = "../../data/external/ocr"  
    image_paths = []
    labels = []
    for filename in os.listdir(image_dir):
        if filename.endswith(".png"):
            label = os.path.splitext(filename)[0]
            image_paths.append(os.path.join(image_dir, filename))
            label = label.split('_')[1]
            labels.append(label)

    max_len = max(len(label) for label in labels)

    train_size = int(0.8 * len(image_paths))
    val_size = int(0.1 * len(image_paths))
    test_size = len(image_paths) - train_size - val_size
    train_paths, val_paths, test_paths = (
        image_paths[:train_size], 
        image_paths[train_size:train_size + val_size], 
        image_paths[train_size + val_size:]
    )
    train_labels, val_labels, test_labels = (
        labels[:train_size], 
        labels[train_size:train_size + val_size], 
        labels[train_size + val_size:]
    )

    train_dataset = OCRDataset(train_paths, train_labels)
    val_dataset = OCRDataset(val_paths, val_labels)
    test_dataset = OCRDataset(test_paths, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = OCRModel(num_classes=53)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model.to(device)

    num_epochs = 5
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels) 
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        correct_chars = 0
        total_chars = 0
        predictions = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                
                for i in range(len(labels)):
                    predicted_indices = outputs[i].argmax(dim=0) 
                    predicted_label = decode_label(predicted_indices, train_dataset.char2idx)
                    true_label = decode_label(labels[i], train_dataset.char2idx)
                    predictions.append((predicted_label, true_label))
                    if i%100==0:
                        print(f"Predicted: {predicted_label}, True: {true_label}")
                    ignore = ['-', ' ']
                    correct_chars += sum(p == t for p, t in zip(predicted_label, true_label) if p not in ignore and t not in ignore)
                    total_chars += sum(1 for t in true_label if t not in ignore)

                if len(predictions) >= 20:
                    break

        val_loss /= len(val_loader)
        avg_correct_chars = correct_chars / total_chars
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss}, Val Loss: {val_loss}, Avg Char Accuracy: {avg_correct_chars}")

    def random_baseline():
        correct_chars = 0
        total_chars = 0
        for i in range(1000):
            true_label = val_labels[i]
            # predicted_label = ''.join(np.random.choice(list(string.ascii_lowercase) + list(string.ascii_uppercase) + ['-'], len(true_label)))
            predicted_label = ''.join(np.random.choice(list(string.ascii_lowercase) + list(string.ascii_uppercase) + ['-'], len(true_label)))
            ignore = ['-', ' ']
            correct_chars += sum(p == t for p, t in zip(predicted_label, true_label) if p not in ignore and t not in ignore)
            total_chars += sum(1 for t in true_label if t not in ignore)
        return correct_chars / total_chars

    print(f"Random Baseline Accuracy: {random_baseline()}")
# train_model()

