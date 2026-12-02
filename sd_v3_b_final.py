# combination of sentence embeddings and CountVectorizer\

# Final Spam Detection Model – Version 3B
# Features:
# - CountVectorizer word counts
# - Standardized message length
# - Saved MPNet sentence embeddings
#
# Classifier:
# Logistic Regression tuned with 5-fold Stratified GridSearchCV.
# Selection metric: spam-class F1-score.
#
# Best parameters:
# C = 1
# class_weight = "balanced"
#
# Final test performance:
# Accuracy        = 97.86%
# Spam precision  = 0.95
# Spam recall     = 0.95
# Spam F1-score   = 0.95
#
# Confusion matrix:
# [[1690, 22],
#  [  25, 456]]
#
# Conclusion:
# Combining word counts, message length, and MPNet embeddings produced
# the best-performing spam detection model.

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("sms_dataset.csv")

df["target_num"] = df["target"].map({
    "ham": 0,
    "spam": 1
})

x = df["text"]
y = df["target_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

x_train_embeddings = np.load("train_chunk_article_numbers.npy")
x_test_embeddings = np.load("test_chunk_article_numbers.npy")

embedding_columns = [
    f"mpnet_{number}"
    for number in range(x_train_embeddings.shape[1])
]

train_table = pd.DataFrame(
    x_train_embeddings,
    columns=embedding_columns
)

test_table = pd.DataFrame(
    x_test_embeddings,
    columns=embedding_columns
)

train_table.insert(
    0,
    "message_length",
    x_train.reset_index(drop=True).str.len()
)

train_table.insert(
    0,
    "text",
    x_train.reset_index(drop=True)
)

test_table.insert(
    0,
    "message_length",
    x_test.reset_index(drop=True).str.len()
)

test_table.insert(
    0,
    "text",
    x_test.reset_index(drop=True)
)

feature_processor = ColumnTransformer(
    transformers=[
        (
            "word_counts",
            CountVectorizer(),
            "text"
        ),
        (
            "message_length",
            StandardScaler(),
            ["message_length"]
        ),
        (
            "mpnet",
            "passthrough",
            embedding_columns
        )
    ],
    sparse_threshold=1.0
)

pipeline = Pipeline([
    (
        "features",
        feature_processor
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=3000
        )
    )
])

parameter_grid = {
    "classifier__C": [
        1,
        2,
        5,
        10,
        20
    ],
    "classifier__class_weight": [
        None,
        "balanced"
    ]
}

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1,
    refit=True,
    verbose=2
)

grid_search.fit(
    train_table,
    y_train.to_numpy()
)

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest cross-validation spam F1:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

predictions = best_model.predict(
    test_table
)

print("\nTest accuracy:")
print(
    accuracy_score(
        y_test,
        predictions
    )
)

print("\nTest confusion matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

print("\nTest classification report:")
print(
    classification_report(
        y_test,
        predictions
    )
)
