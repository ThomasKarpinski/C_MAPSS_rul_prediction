import pandas as pd

def preprocess_test_data(
    fitted_scaler,
    drop_columns_from_train,
    test_path="data/test_FD001.txt",
    rul_path="data/RUL_FD001.txt",
    RUL_MAX=125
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
    true_rul.columns = ['RUL']

    last_cycle_df = test_df.groupby('unit_number').last().reset_index()
    last_cycle_df['RUL'] = true_rul['RUL'].clip(upper=RUL_MAX)

    last_cycle_df = last_cycle_df.drop(columns=drop_columns_from_train, errors='ignore')

    excluded = ['unit_number', 'time_in_cycles', 'max_cycles', 'RUL']
    feature_columns = [c for c in last_cycle_df.columns if c not in excluded]

    last_cycle_df[feature_columns] = fitted_scaler.transform(last_cycle_df[feature_columns])

    return last_cycle_df

