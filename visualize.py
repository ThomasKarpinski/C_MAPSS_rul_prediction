import matplotlib.pyplot as plt
import pandas as pd
import torch
import numpy as np
import os
from cnn_test import ConvNet, EngineData 

ENGINE_ID_TO_PLOT = 15
SEQUENCE_LENGTH = 30
INPUT_FEATURES = 17
SMOOTHING_ALPHA = 0.2
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if not os.path.exists('Plots'):
    os.makedirs('Plots')

df_test = pd.read_csv('data/processed_test_FD001.csv')

engine_data = df_test[df_test['unit_number'] == ENGINE_ID_TO_PLOT]

cols_to_exclude = ['unit_number', 'time_in_cycles', 'RUL', 'max_cycle']
feature_cols = [col for col in df_test.columns if col not in cols_to_exclude]

features = engine_data[feature_cols].values.astype(np.float32)
rul_true = engine_data['RUL'].values.astype(np.float32)

x_batch = []
y_true = []

num_rows = features.shape[0]
for i in range(num_rows - SEQUENCE_LENGTH + 1):
    window = features[i : i + SEQUENCE_LENGTH]
    label = rul_true[i + SEQUENCE_LENGTH - 1]
    
    x_batch.append(window)
    y_true.append(label)

x_batch = torch.tensor(np.array(x_batch)).to(device)
y_true = np.array(y_true)

model = ConvNet(num_features=INPUT_FEATURES, sequence_length=SEQUENCE_LENGTH).to(device)
try:
    model.load_state_dict(torch.load('best_model_fd001.pth', map_location=device))
    model.eval()
except FileNotFoundError:
    print("Błąd: Nie znaleziono pliku modelu 'best_model_fd001.pth'")
    exit()

with torch.no_grad():
    y_pred = model(x_batch)
    y_pred = y_pred.cpu().numpy().flatten()

def smooth_predictions(predictions, alpha=0.3):

    smoothed = [predictions[0]]
    for i in range(1, len(predictions)):
        previous = smoothed[-1]
        current = predictions[i]
        new_value = alpha * current + (1 - alpha) * previous
        smoothed.append(new_value)
    return np.array(smoothed)

y_pred_smooth = smooth_predictions(y_pred, alpha=SMOOTHING_ALPHA)

plt.figure(figsize=(12, 6))

plt.plot(np.clip(y_true, None, 125), label='Real RUL (Target)', color='green', linewidth=3)


plt.plot(y_pred, label='Raw CNN Output (Noisy)', color='red', linestyle='--', linewidth=1, alpha=0.4)

plt.plot(y_pred_smooth, label=f'Smoothed Prediction (EMA alpha={SMOOTHING_ALPHA})', color='red', linewidth=2.5)

plt.title(f'Degradation prediction for Engine No. {ENGINE_ID_TO_PLOT}', fontsize=16)
plt.xlabel('Time Elapsed (Window Steps)', fontsize=12)
plt.ylabel('RUL (Remaining Useful Life)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

output_filename = f'Plots/engine_{ENGINE_ID_TO_PLOT}_rul_prediction_smooth_best.png'
plt.savefig(output_filename)
print(f"Wykres zapisano jako: {output_filename}")
plt.show()