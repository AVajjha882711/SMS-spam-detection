# SMS SPAM DETECTION - BASELINE MODEL (VERSION 1)
#
# Goal:
# Classify text messages as either ham or spam.
#
# Dataset:
# - Total messages: 10,961
# - Columns used: text, target
# - No missing values
# - Class distribution:
#   ham  = 8,555
#   spam = 2,406
#
# Preprocessing:
# - Converted target labels:
#   ham  -> 0
#   spam -> 1
# - Split data using train_test_split with stratify=y
# - Converted text into numerical features using CountVectorizer
#
# Models tested:
# - CountVectorizer + MultinomialNB
# - TF-IDF + MultinomialNB
# - CountVectorizer + LogisticRegression
# - TF-IDF + LogisticRegression
#
# Final selected model:
# CountVectorizer + Tuned LogisticRegression
#
# Final model parameters:
# LogisticRegression(
#     C=5,
#     class_weight="balanced",
#     max_iter=1000
# )
#
# Final performance:
# Accuracy        = 96.31%
# Spam precision = 0.94
# Spam recall    = 0.89
# Spam F1-score  = 0.91
#
# Confusion Matrix:
# [[1684,  28],
#  [  53, 428]]
#
# Interpretation:
# - The model performs well overall.
# - It catches most spam messages while keeping false spam predictions low.
# - class_weight="balanced" helped improve spam recall by giving more importance
#   to the minority class.
# - CountVectorizer worked better than TF-IDF for this final model.
#
# Final use:
# The trained vectorizer converts new messages into numerical features,
# and the trained Logistic Regression model predicts whether the message is
# spam or ham.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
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

x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

model = LogisticRegression(
    C=5,
    class_weight="balanced",
    max_iter=1000
)

model.fit(x_train_vectorized, y_train)

predictions = model.predict(x_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy score:")
print(accuracy)
print()

cm = confusion_matrix(y_test, predictions)

print("Confusion matrix:")
print(cm)
print()

print("Classification report:")
print(classification_report(y_test, predictions))

def predict_message(message):
    message_vectorized = vectorizer.transform([message])
    prediction = model.predict(message_vectorized)[0]

    if prediction == 1:
        return "spam"
    else:
        return "ham"

print(predict_message("Congratulations! You won a free prize"))
print(predict_message("Hey, are you coming to class tomorrow?"))
