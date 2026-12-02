# SMS Spam Detection Using Machine Learning

## Overview

A machine learning project focused on classifying SMS messages as spam or ham (non-spam). The project explores traditional Natural Language Processing (NLP) techniques, feature engineering and transformer-based semantic embeddings through iterative model development.

## Dataset

- Total messages: 10,961
- Ham messages: 8,555
- Spam messages: 2,406
- Training-test split: 80:20
- Stratified sampling with a random state of 42

The dataset is not included in this repository because its original source and redistribution licence could not be verified.

## Model Development

Four model versions were developed to evaluate the effectiveness of different feature extraction techniques.

| Version | Feature Extraction | Classifier | Test Accuracy | Spam F1 |
|---|---|---|---|---|
| V1 | CountVectorizer | Logistic Regression | 96.31% | 0.91 |
| V2 | CountVectorizer + Message Length | Logistic Regression | 96.72% | 0.92 |
| V3A | MPNet Sentence Embeddings | Logistic Regression | 96.72% | 0.92 |
| V3B | CountVectorizer + Message Length + MPNet Embeddings | Logistic Regression | 97.86% | 0.95 |

## Final Model

Version 3B combines lexical, numerical and semantic features using a Scikit-learn pipeline.

- CountVectorizer for word frequency representation.
- StandardScaler for message-length features.
- Pretrained all-mpnet-base-v2 sentence embeddings for semantic representation.
- Logistic Regression for binary classification.
- Five-fold stratified cross-validation.
- GridSearchCV for hyperparameter optimisation using spam-class F1 as the selection metric.

### Recorded Test Results

| Metric | Value |
|---|---:|
| Accuracy | 97.86% |
| Spam Precision | 0.95 |
| Spam Recall | 0.95 |
| Spam F1-score | 0.95 |

### Confusion Matrix

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 1,690 | 22 |
| Actual Spam | 25 | 456 |

## Key Findings

- Incorporating message length improved the baseline model.
- MPNet embeddings alone achieved comparable performance to traditional NLP features combined with message length.
- Combining lexical, numerical and semantic features produced the best recorded classification performance.
- Class weighting and hyperparameter optimisation helped address class imbalance.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- MPNet

## Repository Structure

- `sd_v1.py` — CountVectorizer baseline model.
- `sd_v2.py` — Baseline model with message-length features.
- `sd_v3_a.py` — MPNet embedding-based classification.
- `final_sd_v3_b.py` — Combined feature classification and hyperparameter optimisation.

## Installation and Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

Place a compatible `sms_dataset.csv` file in the root directory.

The dataset must contain the following columns:

- `text`: SMS message content.
- `target`: Classification label (`ham` or `spam`).

### 3. Generate sentence embeddings

```bash
python generate_embeddings.py
```

This step is required for versions 3A and 3B.

### 4. Run the models

```bash
python sd_v1.py
python sd_v2.py
python sd_v3_a.py
python final_sd_v3_b.py
```

Each script reports classification accuracy, a confusion
matrix and a classification report.

## Reproducibility

The reported performance metrics are from the original
experiments. Exact reproduction requires the original dataset,
identical data ordering and compatible library versions.

The original dataset is not distributed with this repository
because its source and redistribution licence could not be
verified. Alternative datasets may produce different results.


## Licence

The source code is released under the MIT Licence. Third-party datasets and pretrained models remain subject to their respective licensing terms.
