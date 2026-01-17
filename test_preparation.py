# test_preparation.py
import pandas as pd

def preprocess_test_data(
    fitted_scaler,
    drop_columns_from_train,
    test_path="data/test_FD001.txt",
    rul_path="data/RUL_FD001.txt"
):
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    test_df = pd.read_csv(test_path, sep=" ", header=None)
    test_df.drop(columns=[26, 27], inplace=True)
    test_df.columns = columns

    true_rul = pd.read_csv(rul_path, sep='\s+', header=None)
    test_df['RUL'] = true_rul[0]

    test_df = test_df.drop(columns=drop_columns_from_train)

    excluded = ['unit_number', 'time_in_cycles', 'max_cycles', 'RUL']
    feature_columns = [c for c in test_df.columns if c not in excluded]

    test_df[feature_columns] = fitted_scaler.transform(test_df[feature_columns])

    return test_df
