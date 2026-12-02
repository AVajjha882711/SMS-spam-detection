# Sentence transformer baseline model - MPNet

# Spam Detection – Version 3A
# Uses saved MPNet sentence embeddings as the only input features.
# Logistic Regression was tuned using 5-fold Stratified GridSearchCV.
# Selection metric: spam-class F1-score.
# Best settings: C=20, class_weight=None.
# Final test performance:
# Accuracy = 96.72%
# Spam precision = 0.95
# Spam recall = 0.90
# Spam F1-score = 0.92

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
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

# embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# x_train_embeddings = embedding_model.encode(
#     x_train.tolist(),
#     batch_size=32,
#     show_progress_bar=True,
#     convert_to_numpy=True
# )

# x_test_embeddings = embedding_model.encode(
#     x_test.tolist(),
#     batch_size=32,
#     show_progress_bar=True,
#     convert_to_numpy=True
# )

# np.save("train_chunk_article_numbers.npy", x_train_embeddings)
# np.save("test_chunk_article_numbers.npy", x_test_embeddings)

x_train_embeddings = np.load("train_chunk_article_numbers.npy")
x_test_embeddings = np.load("test_chunk_article_numbers.npy")

model = LogisticRegression(
    C=20,
    class_weight=None,
    max_iter=2000
)

model.fit(x_train_embeddings, y_train)

predictions = model.predict(x_test_embeddings)

print("Test accuracy:")
print(accuracy_score(y_test, predictions))
print()

print("Test confusion matrix:")
print(confusion_matrix(y_test, predictions))
print()

print("Test classification report:")
print(classification_report(y_test, predictions))