import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import os
import tensorflow as tf

from data_preparation import preprocess_train_data
from test_preparation import preprocess_test_data


# Custom callback to save predictions at the end of each epoch
class SaveEpochPredictions(tf.keras.callbacks.Callback):
    def __init__(self, X_test, y_test, output_dir):
        self.X_test = X_test
        self.y_test = y_test
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(self.X_test)

        plt.figure(figsize=(12, 6))
        plt.scatter(self.y_test, y_pred, alpha=0.5)
        plt.plot(
            [self.y_test.min(), self.y_test.max()],
            [self.y_test.min(), self.y_test.max()],
            "k--",
            lw=2,
        )
        plt.xlabel("True RUL")
        plt.ylabel("Predicted RUL")
        plt.title(f"Epoch {epoch + 1} - True RUL vs. Predicted RUL")
        plt.savefig(os.path.join(self.output_dir, f"epoch_{epoch + 1:03d}.png"))
        plt.close()


def create_sequences(df, feature_columns, sequence_length=50):
    sequences = []
    labels = []
    for unit_id in df["unit_number"].unique():
        unit_df = df[df["unit_number"] == unit_id]
        for i in range(len(unit_df) - sequence_length):
            sequences.append(
                unit_df[feature_columns].iloc[i : i + sequence_length].values
            )
            labels.append(unit_df["RUL"].iloc[i + sequence_length])
    return np.array(sequences), np.array(labels)


def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))

    model.compile(optimizer=Adam(learning_rate=0.01), loss="mean_squared_error")
    return model


def main():
    # Preprocess data
    train_df, scaler, drop_columns = preprocess_train_data()
    test_df = preprocess_test_data(scaler, drop_columns)

    # Define feature columns
    all_columns = train_df.columns
    excluded_columns = ["unit_number", "time_in_cycles", "max_cycles", "RUL"]
    feature_columns = [col for col in all_columns if col not in excluded_columns]

    # Create sequences
    sequence_length = 50
    X_train, y_train = create_sequences(train_df, feature_columns, sequence_length)

    # For the test set, we need to handle the case where the number of rows is less than the sequence length
    # and also prepare the test data for the last sequence prediction
    X_test_list = []
    y_test_list = []
    for unit_id in test_df["unit_number"].unique():
        unit_df = test_df[test_df["unit_number"] == unit_id]
        if len(unit_df) >= sequence_length:
            X_test_list.append(unit_df[feature_columns].iloc[-sequence_length:].values)
            y_test_list.append(unit_df["RUL"].iloc[-1])

    X_test = np.array(X_test_list)
    y_test = np.array(y_test_list)

    # Build and train model
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_model(input_shape)

    early_stopping = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    # Create custom callback instance
    epoch_predictions_callback = SaveEpochPredictions(
        X_test, y_test, "epoch_predictions"
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=256,
        validation_split=0.2,
        callbacks=[early_stopping, epoch_predictions_callback],
        verbose=1,
    )

    # Evaluate model
    test_loss = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss}")

    # Get predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"R^2 Score: {r2}")
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")

    # Plot training history
    plt.figure(figsize=(12, 6))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss Over Epochs", fontsize=16)
    plt.ylabel("Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)
    plt.savefig("model_loss.png")
    plt.close()

    # Plot predictions vs. true values
    plt.figure(figsize=(12, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, label="Predicted vs. True")
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "k--",
        lw=2,
        label="Ideal",
    )
    plt.xlabel("True RUL")
    plt.ylabel("Predicted RUL")
    plt.title(
        f"True RUL vs. Predicted RUL\nR^2 Score: {r2:.3f} | RMSE: {rmse:.3f} | MAE: {mae:.3f}",
        fontsize=16,
    )
    plt.legend()
    plt.grid(True)
    plt.savefig("predictions.png")
    plt.close()

    # Plot error distribution
    errors = y_test - y_pred.flatten()
    plt.figure(figsize=(12, 6))
    plt.hist(errors, bins=30, edgecolor="black")
    plt.title("Distribution of Prediction Errors", fontsize=16)
    plt.xlabel("Prediction Error (True - Predicted)")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.savefig("error_distribution.png")
    plt.close()

    # Plot predictions for a few sample units
    plt.figure(figsize=(15, 10))
    sample_units = np.random.choice(
        test_df["unit_number"].unique(), size=4, replace=False
    )
    for i, unit_id in enumerate(sample_units):
        unit_df = test_df[test_df["unit_number"] == unit_id]

        # Create sequences for the selected unit
        unit_sequences = []
        for j in range(len(unit_df) - sequence_length + 1):
            unit_sequences.append(
                unit_df[feature_columns].iloc[j : j + sequence_length].values
            )

        if not unit_sequences:
            continue

        unit_sequences = np.array(unit_sequences)
        unit_preds = model.predict(unit_sequences)

        plt.subplot(2, 2, i + 1)
        plt.plot(
            unit_df["time_in_cycles"].iloc[sequence_length - 1 :],
            unit_df["RUL"].iloc[sequence_length - 1 :],
            label="True RUL",
        )
        plt.plot(
            unit_df["time_in_cycles"].iloc[sequence_length - 1 :],
            unit_preds,
            label="Predicted RUL",
            linestyle="--",
        )
        plt.title(f"Unit {unit_id}", fontsize=14)
        plt.xlabel("Time in Cycles")
        plt.ylabel("RUL")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig("sample_predictions.png")
    plt.close()


from visualization import create_animation

if __name__ == "__main__":
    main()
    create_animation("epoch_predictions", "training_animation.gif", fps=2)
