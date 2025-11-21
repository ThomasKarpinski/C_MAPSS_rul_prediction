import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_train_data():
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    train_df = pd.read_csv("CMPASSData/train_FD001.txt", sep=" ", header=None)

    train_df.drop(columns=[26, 27], inplace=True)
    train_df.columns = columns

    rul = train_df.groupby("unit_number")["time_in_cycles"].max().reset_index()
    rul.columns = ["unit_number", "max_cycles"]

    train_df = train_df.merge(rul, on="unit_number")

    train_df["RUL"] = train_df["max_cycles"] - train_df["time_in_cycles"]

    data_std = train_df.std()
    zero_columns = data_std[data_std == 0]
    drop_columns = zero_columns.index

    # print(f"Dropping columns: {drop_columns.tolist()}") # Removed print statement

    train_df = train_df.drop(columns=drop_columns)

    # Define columns for scaling
    all_columns = train_df.columns
    excluded_columns = ['unit_number', 'time_in_cycles', 'max_cycles', 'RUL'] 
    feature_columns = [col for col in all_columns if col not in excluded_columns]

    # Initialize and apply StandardScaler
    scaler = StandardScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])

    return train_df, scaler, drop_columns

if __name__ == "__main__":
    train_df_processed, fitted_scaler, dropped_train_cols = preprocess_train_data()
    print("Train data preprocessing complete.")
    print(f"Processed train_df head:\n{train_df_processed.head().to_string()}")
    print(f"Columns dropped from training data: {dropped_train_cols.tolist()}")
    # You can also inspect the fitted_scaler here if needed
