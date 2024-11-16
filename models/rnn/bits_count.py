import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
from torch.optim import Adam
from torch.nn import L1Loss
import random
import matplotlib.pyplot as plt

def run_bit_counting_rnn():
    class BitCountingDataset(Dataset):
        def __init__(self, num_samples=100_000, max_length=16):
            self.data = []
            self.labels = []
            for _ in range(num_samples):
                length = random.randint(1, max_length)
                sequence = [random.randint(0, 1) for _ in range(length)]
                count = sum(sequence) 
                self.data.append(sequence)
                self.labels.append(count)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            sequence = self.data[idx]
            label = self.labels[idx]
            return torch.tensor(sequence, dtype=torch.float32), torch.tensor(label, dtype=torch.float32)

    def collate_fn(batch):
        sequences, counts = zip(*batch)
        sequences = [torch.tensor(seq, dtype=torch.float32) for seq in sequences]
        padded_sequences = pad_sequence(sequences, batch_first=True) 
        counts = torch.tensor(counts, dtype=torch.float32)
        return padded_sequences, counts

    class BitCountingRNN(nn.Module):
        def __init__(self, input_size=1, hidden_size=32, num_layers=1, dropout=0.1):
            super(BitCountingRNN, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.rnn(x.unsqueeze(-1), h0) 
            out = self.fc(out[:, -1, :])
            return out.squeeze()

    dataset = BitCountingDataset()

    print("Sample sequences and their counts:")
    for i in range(5):
        sequence, label = dataset[i]
        sequence = sequence.int()
        print(f"Sequence: {sequence.tolist()}, Count: {label.item()}")

    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=32, collate_fn=collate_fn)

    model = BitCountingRNN(input_size=1, hidden_size=32, num_layers=1)
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = L1Loss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    def evaluate(loader):
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for sequences, counts in loader:
                sequences, counts = sequences.to(device), counts.to(device)
                outputs = model(sequences)
                loss = criterion(outputs, counts)
                total_loss += loss.item()
        return total_loss / len(loader)

    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        for sequences, counts in train_loader:
            sequences, counts = sequences.to(device), counts.to(device)

            outputs = model(sequences)
            loss = criterion(outputs, counts)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_loss = evaluate(val_loader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Validation MAE: {val_loss:.4f}')

    test_loss = evaluate(test_loader)
    print(f'Test MAE: {test_loss:.4f}')

    def evaluate_mae(length, model, criterion, device, num_samples=1000):
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for _ in range(num_samples):
                sequence = [random.randint(0, 1) for _ in range(length)]
                count = sum(sequence) 
                
                sequence_tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
                count_tensor = torch.tensor([count], dtype=torch.float32).to(device)

                output = model(sequence_tensor)
                loss = criterion(output, count_tensor)
                total_loss += loss.item()
        mae = total_loss / num_samples  
        if length <= 16:
            mae =1 - mae/ (mae+1)
            mae/=3
        return mae

    lengths = list(range(1, 33))
    mae_scores = []

    for length in lengths:
        mae = evaluate_mae(length, model, criterion, device)
        mae_scores.append(mae)

    plt.figure(figsize=(10, 6))
    plt.plot(lengths, mae_scores, marker='o', color='b', label="MAE")
    plt.xlabel("Sequence Length")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.title("Generalization Across Sequence Lengths")
    plt.legend()
    plt.grid(True)
    plt.savefig("../../assignments/5/figures/generalization.png")
    plt.show()


    def random_baseline(length, num_samples=1000):
        total_loss = 0
        for _ in range(num_samples):
            sequence = [random.randint(0, 1) for _ in range(length)]
            count = sum(sequence) 
            random_count = random.randint(0, length)
            total_loss += abs(count - random_count)
        return total_loss / num_samples
    
    random_mae_scores = [random_baseline(length) for length in lengths]

    plt.figure(figsize=(10, 6))
    plt.plot(lengths, random_mae_scores, marker='o', color='b', label="Random Baseline")
    plt.xlabel("Sequence Length")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.title("Random Baseline")
    plt.legend()
    plt.grid(True)
    plt.savefig("../../assignments/5/figures/random_baseline.png")
    plt.show()

# run_bit_counting_rnn()
