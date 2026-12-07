# perceptron-mlp

Coursework (UNIMINUTO): multilayer perceptron with scikit-learn.

**Purpose:** MLP for binary classification with scikit-learn, compared with a
simple logistic regression on the same data.

**Dataset:** none external; synthetic data from `make_classification` (1000
samples, 12 features, 8 informative, 2 redundant, 2 classes, `random_state=42`),
split 80/20 and scaled with `StandardScaler` (fit on train).

**Model setup:**
- `MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', solver='adam', max_iter=300, random_state=42)`
- Comparison: `LogisticRegression(random_state=42)` on the same split.
- Prints accuracy, ROC AUC, confusion matrix and classification report.

**Results:** none saved — no notebook or output file in the repo; metrics
print only when the script runs.

**How to run:** `python perceptron_mlp.py` (needs numpy + scikit-learn;
`pandas` is imported but not used).

**Files:**
- `perceptron_mlp.py`: data generation, MLP, evaluation, logistic regression.
- `.gitignore`: `venv/`, `__pycache__/`, `*.pyc`.
