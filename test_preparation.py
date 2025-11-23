import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from data_preparation import preprocess_train_data # Import the function from data_preparation.py

def preprocess_test_data(fitted_scaler, drop_columns_from_train):
    # Define column names (same as in data_preparation.py)
    # This should ideally be passed from data_preparation for full robustness
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    # Load the test data
    test_df = pd.read_csv("CMPASSData/test_FD001.txt", sep=" ", header=None)
    test_df.drop(columns=[26, 27], inplace=True)
    test_df.columns = columns

    # Load the true RUL values for the test set
    true_rul = pd.read_csv("CMPASSData/RUL_FD001.txt", sep='\s+', header=None, engine='python')
    true_rul.columns = ['RUL']
    true_rul['unit_number'] = true_rul.index + 1

    # Get the max cycle for each unit in test data
    max_cycles_df = test_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles_df.columns = ['unit_number', 'max_cycles']

    # Merge max_cycles and true_rul
    test_df = test_df.merge(max_cycles_df, on='unit_number')
    test_df = test_df.merge(true_rul, on='unit_number')

    # Calculate RUL
    test_df['RUL'] = test_df['RUL'] + test_df['max_cycles'] - test_df['time_in_cycles']
    test_df.drop(columns=['max_cycles'], inplace=True)

    # IMPORTANT: Drop the *exact same* constant columns identified from the training data.
    print(f"Dropping columns from test_df (from train data): {drop_columns_from_train.tolist()}") # Keep print for feedback
    test_df = test_df.drop(columns=drop_columns_from_train)

    # Define columns for scaling (same logic as in data_preparation.py)
    all_columns = test_df.columns # Use test_df.columns after dropping
    excluded_columns = ['unit_number', 'time_in_cycles', 'RUL'] 
    feature_columns = [col for col in all_columns if col not in excluded_columns]

    # Apply the *fitted* StandardScaler to the test data
    test_df[feature_columns] = fitted_scaler.transform(test_df[feature_columns])
    
    return test_df

if __name__ == "__main__":
    # First, preprocess the training data to get the fitted scaler and dropped columns
    print("Preprocessing training data...")
    train_df_processed, fitted_scaler, dropped_train_cols = preprocess_train_data()
    print("Training data preprocessing complete.")
    print(f"Processed train_df head:\n{train_df_processed.head().to_string()}\n")
    print(f"Columns dropped from training data: {dropped_train_cols.tolist()}\n")

    # Now, preprocess the test data using the scaler and dropped columns fitted/identified on training data
    print("Preprocessing test data...")
    test_df_processed = preprocess_test_data(fitted_scaler, dropped_train_cols)
    print("Test data preprocessing complete.")
    print(f"Processed test_df head:\n{test_df_processed.head().to_string()}")
