# Logistic Regression for Physiological Signals

This project uses logistic regression for two tasks. It classifies ECG recordings into three rhythm classes and compares optimizers and treatments for class imbalance. It also builds a binary glucose-event detector for a scoring rule that heavily penalizes false positives.

## Code and methods

| Script | What it does |
| --- | --- |
| [`part_a.py`](part_a.py) | Implements multinomial softmax regression in NumPy and compares full-batch gradient descent, mini-batch gradient descent, stochastic gradient descent, and mini-batch AdaGrad. |
| [`part_b.py`](part_b.py) | Compares a softmax baseline with two class-weighting schemes and focal loss. |
| [`part_c.py`](part_c.py) | Fits imputation and scaling on training data, ranks linear and squared features, and blends regularized logistic fits. Chooses a threshold on validation data by maximizing recall minus 100 times the false-positive rate, subject to at least 10% recall. |

## Run the project

Install dependencies with `python -m pip install numpy pandas scipy scikit-learn` and provide compatible CSVs separately.

Parts A and B expect 78 numeric features. The training labels are `0`, `1`, or `2` in a column called `label`. The test CSV needs the same feature names. If present, `release_id` is excluded from the features. Both scripts write three probabilities per test row and the learned parameters, in comma-separated text.

~~~bash
mkdir -p outputs
python part_a.py data/rhythm_train.csv data/rhythm_test.csv adagrad \
  outputs/adagrad_predictions.txt outputs/adagrad_weights.txt
python part_b.py data/rhythm_train.csv data/rhythm_test.csv classweight2 \
  outputs/weighted_predictions.txt outputs/weighted_weights.txt
~~~

Part A accepts `full_batch`, `mini_batch`, `sgd`, and `adagrad`. Part B accepts `baseline`, `classweight`, `classweight2`, and `focal`.

Put Part C's `train.csv`, `val.csv`, and `test.csv` in one directory. The first two need binary `label` values with both classes represented, and the test file needs a `release_id` column. The model excludes `patient`, `release_id`, and `label` from its predictors.

~~~bash
python part_c.py data/glucose outputs/glucose_model.pkl outputs/final_features.csv
~~~

The model file contains coefficients, bias, threshold, preprocessing state, and validation metrics. The CSV contains transformed test features and row IDs. Score a transformed row with the sigmoid of its weighted sum plus bias, then compare the probability with the saved threshold.

## Results

AdaGrad had the lowest observed rhythm validation loss (**0.5265**) and the highest macro-average precision (**0.7765**) and balanced accuracy (**0.7186**) among the four optimizers. Class weighting improved minority-class recall at a cost to majority-class recall. The [project report](report.pdf) includes per-class metrics and the glucose threshold experiments.
