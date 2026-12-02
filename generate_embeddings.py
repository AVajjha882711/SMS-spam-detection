import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

df = pd.read_csv("sms_dataset.csv")

x = df["text"]
y = df["target"].map({"ham": 0, "spam": 1})

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

x_train_embeddings = embedding_model.encode(
    x_train.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

x_test_embeddings = embedding_model.encode(
    x_test.tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

np.save("train_chunk_article_numbers.npy", x_train_embeddings)
np.save("test_chunk_article_numbers.npy", x_test_embeddings)

print("Training embeddings:", x_train_embeddings.shape)
print("Testing embeddings:", x_test_embeddings.shape)
print("Embeddings generated successfully.")
