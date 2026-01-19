# data_preparation.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_train_data(train_path="data/train_FD001.txt", RUL_MAX=125):
    columns = [
        "unit_number",
        "time_in_cycles",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    ] + [f"sensor_{i}" for i in range(1, 22)]

    train_df = pd.read_csv(train_path, sep=" ", header=None)
    train_df.drop(columns=[26, 27], inplace=True)  
    train_df.columns = columns

    rul = train_df.groupby("unit_number")["time_in_cycles"].max().reset_index()
    rul.columns = ["unit_number", "max_cycles"]
    train_df = train_df.merge(rul, on="unit_number")

    train_df["RUL"] = train_df["max_cycles"] - train_df["time_in_cycles"]
    train_df["RUL"] = train_df["RUL"].clip(upper=RUL_MAX)  # ograniczenie RUL

    drop_columns = train_df.std()[train_df.std() == 0].index
    train_df = train_df.drop(columns=drop_columns)

    excluded = ['unit_number', 'time_in_cycles', 'max_cycles', 'RUL']
    feature_columns = [c for c in train_df.columns if c not in excluded]

    scaler = StandardScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])

    return train_df, scaler, drop_columns
