import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
# Assuming preprocess_train_data is in a file named data_preparation.py
from data_preparation import preprocess_train_data 

def preprocess_test_data(fitted_scaler, drop_columns_from_train):
    # Define column names
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    # Load the test data
    # Ensure the path is correct
    test_df = pd.read_csv("CMAPSSData/test_FD001.txt", sep=" ", header=None)
    test_df.drop(columns=[26, 27], inplace=True)
    test_df.columns = columns

    # --- FIXING THE RUL CALCULATION LOGIC ---
    # Load the true RUL values (ground truth for the last observed cycle)
    true_rul_df = pd.read_csv("CMAPSSData/RUL_FD001.txt", sep='\\s+', header=None, engine='python')
    true_rul_df.columns = ['true_rul_at_end']
    true_rul_df['unit_number'] = true_rul_df.index + 1  # Create unit_number to merge

    # Calculate the last cycle (max cycle) for each unit in the test data
    max_cycles_df = test_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles_df.columns = ['unit_number', 'max_cycle_in_test']

    # Merge RUL info into the test dataframe
    test_df = test_df.merge(true_rul_df, on='unit_number', how='left')
    test_df = test_df.merge(max_cycles_df, on='unit_number', how='left')

    # Calculate RUL for every row:
    # Current RUL = (Remaining life at end) + (How many cycles elapsed since then? No, wait.)
    # Correct Logic: The True RUL is defined at the LAST observed cycle.
    # So, RUL at time t = True_RUL_at_end + (Max_Cycle - Current_Time)
    test_df['RUL'] = test_df['true_rul_at_end'] + (test_df['max_cycle_in_test'] - test_df['time_in_cycles'])

    # Drop helper columns
    test_df.drop(columns=['true_rul_at_end', 'max_cycle_in_test'], inplace=True)
    # ----------------------------------------

    # --- REMOVING OP_SETTINGS AS REQUESTED ---
    # We drop them explicitly to ensure they don't enter the model
    op_settings_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]
    print(f"Dropping operational settings: {op_settings_cols}")
    test_df.drop(columns=op_settings_cols, inplace=True)

    # Drop constant columns identified in training (sensors with 0 variance)
    print(f"Dropping columns from test_df (from train data): {drop_columns_from_train.tolist()}")
    test_df = test_df.drop(columns=drop_columns_from_train)

    # Identify features to scale
    # We need to exclude non-feature columns. 
    # Note: op_settings are already dropped, so they won't be in test_df.columns
    excluded_columns = ['unit_number', 'time_in_cycles', 'RUL'] 
    feature_columns = [col for col in test_df.columns if col not in excluded_columns]

    # Apply the FITTED scaler (do not fit on test data!)
    test_df[feature_columns] = fitted_scaler.transform(test_df[feature_columns])
    
    return test_df

if __name__ == "__main__":
    # 1. Preprocess Training Data
    print("--- Preprocessing Training Data ---")
    train_df_processed, fitted_scaler, dropped_train_cols = preprocess_train_data()
    
    # Force drop op_settings from train if they weren't dropped inside the imported function
    # This ensures consistency if your data_preparation.py didn't do it yet.
    op_cols = [col for col in ["op_setting_1", "op_setting_2", "op_setting_3"] if col in train_df_processed.columns]
    if op_cols:
        print(f"Removing op_settings from train result for consistency: {op_cols}")
        train_df_processed.drop(columns=op_cols, inplace=True)
    
    print("Training data preprocessing complete.")

    # 2. Preprocess Test Data
    print("\n--- Preprocessing Test Data ---")
    test_df_processed = preprocess_test_data(fitted_scaler, dropped_train_cols)
    print("Test data preprocessing complete.")
    
    # 3. Save to CSV
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True) # Create directory if it doesn't exist

    train_output_path = os.path.join(output_dir, "processed_train_FD001.csv")
    test_output_path = os.path.join(output_dir, "processed_test_FD001.csv")

    train_df_processed.to_csv(train_output_path, index=False)
    test_df_processed.to_csv(test_output_path, index=False)

    print(f"\nFiles saved successfully:")
    print(f"Train: {train_output_path}")
    print(f"Test:  {test_output_path}")
    
    print(f"\nProcessed test_df head:\n{test_df_processed.head().to_string()}")