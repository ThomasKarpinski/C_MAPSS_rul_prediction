import torch
import torch.nn as nn
import numpy as np
import math
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from cnn import EngineData, ConvNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 32
SEQUENCE_LENGTH = 30
INPUT_FEATURES = 17


test_dataset = EngineData(csv_file='data/processed_test_FD001.csv', sequence_length=SEQUENCE_LENGTH)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False) 

model = ConvNet(num_features=INPUT_FEATURES, sequence_length=SEQUENCE_LENGTH).to(device)
try:
    model.load_state_dict(torch.load('best_model_fd001.pth', map_location=device))
    print("Model loaded successfully from 'best_model_fd001.pth'.")
except FileNotFoundError:
    print("Error: Could not find the model file 'best_model_fd001.pth'. Please ensure it exists in the current directory.")
    exit()

model.eval() 
predictions = []
targets = []

with torch.no_grad():
    for sequences, labels in test_loader:
        sequences = sequences.to(device)
        labels = labels.to(device)
        
        outputs = model(sequences)
        
        predictions.extend(outputs.view(-1).cpu().numpy())
        targets.extend(labels.view(-1).cpu().numpy())

predictions = np.array(predictions)
targets = np.array(targets)

errors = predictions - targets

mse = mean_squared_error(targets, predictions)
rmse = math.sqrt(mse)
mae = mean_absolute_error(targets, predictions)
r2 = r2_score(targets, predictions)

non_zero_mask = targets > 0
if np.sum(non_zero_mask) > 0:
    mape = np.mean(np.abs((targets[non_zero_mask] - predictions[non_zero_mask]) / targets[non_zero_mask])) * 100
else:
    mape = float('nan')

nasa_score = 0
for error in errors:
    if error < 0:
        nasa_score += math.exp(-error/13) - 1
    else:
        nasa_score += math.exp(error/10) - 1

print(f"\n{'='*40}")
print(f"  Results on Test Set")
print(f"{'='*40}")
print(f"RMSE (Root Mean Square Error):     {rmse:.4f}")
print(f"MSE  (Mean Square Error):     {mse:.4f}")
print(f"MAE  (Mean Absolute Error):    {mae:.4f}")
print(f"R2   (Coefficient of Determination):  {r2:.4f}")
print(f"MAPE (Mean Absolute Percentage Error):     {mape:.2f}%")
print(f"{'-'*40}")
print(f"NASA Scoring Function (The lower, the better): {nasa_score:.2f}")
print(f"{'='*40}\n")