# C_MAPSS RUL Prediction

This project predicts the Remaining Useful Life (RUL) of aircraft engines using the C-MAPSS dataset.
The project consists of three python scripts:
1. `data_preparation.py`: This script preprocesses the training data.
2. `test_preparation.py`: This script preprocesses the test data.
3. `model.py`: This script builds, trains, and evaluates an LSTM model.

## Requirements
- Python 3
- pandas
- scikit-learn
- tensorflow
- matplotlib

## Setup
1. Clone the repository.
2. Create a virtual environment and activate it.
3. Install the required packages:
   ```bash
   pip install pandas scikit-learn tensorflow matplotlib
   ```
4. Download the C-MAPSS dataset and extract it into a directory named `CMPASSData` in the root of the project.

## Usage
To train the model and make predictions, run the `model.py` script:
```bash
python3 model.py
```
This will preprocess the data, train the LSTM model, and save a plot of the training and validation loss to `model_loss.png`.
