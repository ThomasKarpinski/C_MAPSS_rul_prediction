import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def preprocess_train_data():
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    train_df = pd.read_csv("CMAPSSData/train_FD001.txt", sep=" ", header=None)

    train_df.drop(columns=[26, 27], inplace=True)
    train_df.columns = columns

    train_df.drop(columns=["op_setting_1", "op_setting_2", "op_setting_3"], inplace=True)

    rul = train_df.groupby("unit_number")["time_in_cycles"].max().reset_index()
    rul.columns = ["unit_number", "max_cycles"]

    train_df = train_df.merge(rul, on="unit_number")

    train_df["RUL"] = train_df["max_cycles"] - train_df["time_in_cycles"]

    data_std = train_df.std()
    zero_columns = data_std[data_std == 0]
    drop_columns = zero_columns.index

    train_df = train_df.drop(columns=drop_columns)

    # Defining columns for scaling
    all_columns = train_df.columns
    excluded_columns = ['unit_number', 'time_in_cycles', 'max_cycles', 'RUL'] 
    feature_columns = [col for col in all_columns if col not in excluded_columns]

    # Initializing and apply StandardScaler
    scaler = StandardScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])

    print(f"Cycles - Max: {train_df["max_cycles"].min()} Min: {train_df["max_cycles"].max()}  Mean: {train_df["max_cycles"].mean()}")

    train_df.drop(columns=['max_cycles'], inplace=True)

    return train_df, scaler, drop_columns

if __name__ == "__main__":
    train_df_processed, fitted_scaler, dropped_train_cols = preprocess_train_data()
    
    print("Train data preprocessing complete.")
    
    # 1. Define the output directory and filename
    output_dir = "data"
    output_file = "processed_train_FD001.csv"
    output_path = os.path.join(output_dir, output_file)

    # 2. Create the directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 3. Save the dataframe to CSV
    train_df_processed.to_csv(output_path, index=False)
    
    print(f"Data successfully saved to: {output_path}")
    #print(f"Processed train_df head:\n{train_df_processed.head().to_string()}")
    print(f"Columns dropped from training data: {dropped_train_cols.tolist()}")