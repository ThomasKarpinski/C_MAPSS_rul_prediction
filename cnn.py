import math
from sched import scheduler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader, Dataset, random_split
import pandas as pd
import torch.optim as optim

from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import mean_absolute_error, r2_score


class EngineData(Dataset):
    def __init__(self, csv_file, sequence_length):
        self.sequence_length = sequence_length
        
        df = pd.read_csv(csv_file)
        
        feature_cols = [col for col in df.columns if col not in ['unit_number', 'time_in_cycles', 'RUL']]
        
        data_data = df.groupby('unit_number')
        
        self.sequences = []
        self.labels = []
        
        # The "Scissor Method" (Grouping & Windowing)
        for unit_id, group_data in data_data:
            engine_features = group_data[feature_cols].values.astype(np.float32)
            engine_rul = group_data['RUL'].values.astype(np.float32)
            engine_rul = np.clip(engine_rul, a_min=None, a_max=125.0)
            
            num_rows = engine_features.shape[0]
            
            # If the engine life is shorter than the sequence length, we skip it
            # (In FD001 minimum life is ~128, so 30 is safe)
            if num_rows < sequence_length:
                continue
                
            # sliding windows
            for i in range(num_rows - sequence_length + 1):
                # Shape: (30, Number_of_Features)
                window = engine_features[i : i + sequence_length]
                
                label = engine_rul[i + sequence_length - 1]
                
                self.sequences.append(window)
                self.labels.append(label)
        
        # X Shape: (Total_Samples, Sequence_Length, Num_Features)
        # Y Shape: (Total_Samples)
        self.X_tensor = torch.tensor(np.array(self.sequences))
        self.y_tensor = torch.tensor(np.array(self.labels))
        
        print(f"Dataset loaded. Total windows: {len(self.sequences)}")
        print(f"Input Shape: {self.X_tensor.shape}")

    def __getitem__(self, index):
        return self.X_tensor[index], self.y_tensor[index]

    def __len__(self):
        return len(self.sequences)



class ConvNet(nn.Module):
    def __init__(self, num_features, sequence_length):
        super(ConvNet, self).__init__()
        
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        
        # Dropout (prevents rote learning)
        self.dropout = nn.Dropout(p=0.5)
        
        # Flattening size calculation:
        # L=30 -> Pool -> L=15
        # L=15 -> Pool -> L=7 (floor)
        # result: 64 channels * 7 time points = 448
        self._to_linear = 64 * (sequence_length // 4)
                
        self.fc1 = nn.Linear(448, 100)  # fully connected (100 neurons)
        self.fc2 = nn.Linear(100, 1)    # output layer (1 neuron)

    def forward(self, x):        
        # Permute: PyTorch Conv1d chce [Batch, Channels, Sequence]
        x = x.permute(0, 2, 1) 
        
        # Convolutional layers + Pooling
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        
        # Second conv layer
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        
        # flattening
        x = x.view(x.size(0), -1) 
        
        # Fully connected layers + Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        x = self.fc2(x)
        return x



# Test check
if __name__ == "__main__":

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"I'm using: {device}")

    writer = SummaryWriter('runs/cnn_full_metrics_v1')
    # Hyperparameters
    SEQUENCE_LENGTH = 30
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 30

    full_dataset = EngineData(csv_file='data/processed_train_FD001.csv', sequence_length=SEQUENCE_LENGTH)

    # Split dataset into training and validation sets (80% train, 20% val)
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    input_features = full_dataset.X_tensor.shape[2]
    
    model = ConvNet(num_features=input_features, sequence_length=SEQUENCE_LENGTH).to(device)

    # lossfunction + optimizer + scheduler
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_val_loss = float('inf')

    examples = iter(train_loader)
    samples, labels = next(examples)
    writer.add_graph(model, samples.to(device))

    print("Training started...")
    n_total_steps = len(train_loader)

    for epoch in range(NUM_EPOCHS):
        model.train() # turn on the training mode
        train_loss_accum = 0.0
        
        for sequences, labels in train_loader:
            sequences = sequences.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            # Forward
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss_accum += loss.item() * sequences.size(0) # accumulate loss
            
        # calculating average training loss
        avg_train_loss = train_loss_accum / len(train_loader.dataset)

        # validation phase
        model.eval() # turning on the evaluation mode
        val_loss_accum = 0.0

        all_preds = []
        all_targets = []
        
        with torch.no_grad(): 
            for sequences, labels in val_loader:
                sequences = sequences.to(device)
                labels = labels.to(device).unsqueeze(1)
                
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                val_loss_accum += loss.item() * sequences.size(0)

                all_preds.extend(outputs.cpu().numpy().flatten())
                all_targets.extend(labels.cpu().numpy().flatten())
        
        avg_val_loss = val_loss_accum / len(val_loader.dataset)

        # calculating metrics
        val_y_true = np.array(all_targets)
        val_y_pred = np.array(all_preds)

        rmse_val = math.sqrt(avg_val_loss)
        mae_val = mean_absolute_error(val_y_true, val_y_pred)
        r2_val = r2_score(val_y_true, val_y_pred)

        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Loss/Validation', avg_val_loss, epoch)
        writer.add_scalar('Metrics/RMSE', rmse_val, epoch)
        writer.add_scalar('Metrics/MAE', mae_val, epoch)
        writer.add_scalar('Metrics/R2', r2_val, epoch)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar('Parameters/Learning_Rate', current_lr, epoch)
        
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}] | LR: {current_lr:.5f} | '
              f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

        # Saving the best model
        if avg_val_loss < best_val_loss:
            print(f"   --> New record! (Improvement from {best_val_loss:.4f} to {avg_val_loss:.4f}). Save model.")
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model_fd001.pth')
    writer.close()        
    print("\nTraining finished.")
    print(f"Best model (Loss: {best_val_loss:.4f}) saved as 'best_model_fd001.pth'")