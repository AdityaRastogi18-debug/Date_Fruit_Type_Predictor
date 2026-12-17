# Date Fruit Type Predictor

This project uses an Artificial Neural Network (ANN) built with PyTorch to classify
date fruits from measured physical and image-derived features. It also explores
Principal Component Analysis (PCA) to reduce the input dimensionality and compares
test accuracy before and after the reduction.

## Dataset

`DateFruit_Dataset.csv` contains 898 samples, 34 input features, and a target column
named `Class`. The classes are:

- BERHI
- DEGLET
- DOKOL
- IRAQI
- ROTANA
- SAFAVI
- SOGAY

The measurements include fruit geometry and shape descriptors, RGB color
statistics, entropy, and wavelet-derived features. The notebook reports no missing
values in the dataset.

## Workflow

The notebook:

1. Loads the dataset and encodes the fruit class labels.
2. Splits the data into 80% training and 20% test sets using `random_state=42`.
3. Standardizes features using a `StandardScaler` fitted on the training data.
4. Trains and evaluates a PyTorch ANN using all 34 standardized features.
5. Fits PCA to the standardized training data, then transforms the training and
   test data.
6. Trains and evaluates a second ANN using 17 principal components.
7. Compares test accuracy and classification reports for both models.

## ANN Architecture and Training

Both classifiers use the same architecture:

- Input layer: 34 features for the baseline model; 17 PCA components for the
  reduced model
- Two hidden layers with 64 neurons each and ReLU activations
- Output layer with 7 logits, one for each fruit class
- Loss: Cross-entropy
- Optimizer: Adam
- Training duration: 100 epochs
- Batch size: 16

The notebook trains on the training split and evaluates on the held-out test split.
It does not use a separate validation set.

## PCA and Results

The notebook plots cumulative explained variance to explore component selection
and uses 17 principal components for the reduced model. This reduces the feature
count from 34 to 17.

| Model | Input dimensions | Test accuracy |
|---|---:|---:|
| ANN without PCA | 34 | 93.89% (169/180) |
| ANN with PCA | 17 | 94.44% (170/180) |

On the recorded split, PCA reduced the number of input dimensions by half while
test accuracy increased by approximately 0.56 percentage points. This is a result
from one train/test split and training run; it is not a guarantee of performance on
other data.

## Repository Contents

```text
DateFruit_ANN_Classifier.ipynb  Data preparation, ANN training, PCA, and evaluation
DateFruit_Dataset.csv           Date fruit feature dataset
README.md                       Project documentation
```

## Requirements

- Python 3
- NumPy
- pandas
- scikit-learn
- PyTorch
- Matplotlib
- Jupyter Notebook or JupyterLab

Install the dependencies with:

```bash
pip install numpy pandas scikit-learn torch matplotlib jupyter
```

## Run the Notebook

1. Clone or download this repository.
2. Install the dependencies listed above.
3. Open `DateFruit_ANN_Classifier.ipynb` in Jupyter Notebook or JupyterLab.
4. Keep `DateFruit_Dataset.csv` in the same directory as the notebook.
5. Run the notebook cells.

**Notebook note:** The PCA explained-variance section uses `PCA` before the cell
that imports it. For a fresh kernel, move or run
`from sklearn.decomposition import PCA` before the explained-variance cell, then
continue through the PCA evaluation cells.
