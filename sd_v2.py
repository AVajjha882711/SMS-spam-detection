# Feature engineering - SizeOfMessage

# Spam Detection – Version 2
# Features: CountVectorizer word counts + standardized message length.
# Hyperparameters were tuned using 5-fold Stratified GridSearchCV.
# Selection metric: spam-class F1-score.
# Best Logistic Regression settings: C=2, class_weight="balanced".
# Final test performance:
# Accuracy = 96.72%
# Spam precision = 0.94
# Spam recall = 0.90
# Spam F1-score = 0.92

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("sms_dataset.csv")

df["target_num"] = df["target"].map({
    "ham" : 0,
    "spam" : 1
})

x = df["text"]
y = df["target_num"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

vectorizer = CountVectorizer()

def extract_message_length(messages):
    return np.array(
        [len(message) for message in messages]
    ).reshape(-1, 1)


features = FeatureUnion([
    (
        "word_counts",
        CountVectorizer()
    ),
    (
        "message_length",
        Pipeline([
            (
                "extract_length",
                FunctionTransformer(
                    extract_message_length,
                    validate=False
                )
            ),
            (
                "scale_length",
                StandardScaler()
            )
        ])
    )
])


pipeline = Pipeline([
    (
        "features",
        features
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            C = 2,
            class_weight = "balanced"
        )
    )
])


model = pipeline.fit(x_train, y_train)

predictions = model.predict(x_test)


accuracy = accuracy_score(y_test, predictions)
print("Test accuracy:")
print(accuracy)
print()


cm = confusion_matrix(y_test, predictions)
print("Test confusion matrix:")
print(cm)
print()


print("Test classification report:")
print(classification_report(y_test, predictions))

def predict_message(message):
    prediction = model.predict([message])[0]

    if prediction == 1:
        return "spam"
    else:
        return "ham"

print(predict_message("Congratulations! You won a free prize"))
print(predict_message("Hey, are you coming to class tomorrow?"))