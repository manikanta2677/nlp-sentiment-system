import pandas as pd
import re
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("dataset.csv")

print("Columns:", data.columns)
print("Original labels:")
print(data["sentiment"].value_counts())

data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()

label_map = {
    "negative": 0,
    "neg": 0,
    "0": 0,
    "positive": 1,
    "pos": 1,
    "1": 1
}

data["sentiment"] = data["sentiment"].map(label_map)
data = data.dropna(subset=["sentiment", "review"])
data["sentiment"] = data["sentiment"].astype(int)

print("After mapping:")
print(data["sentiment"].value_counts())

if data["sentiment"].nunique() != 2:
    raise ValueError("Dataset must contain both positive and negative labels.")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["review"] = data["review"].apply(clean_text)

X = data["review"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9
    )),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

os.makedirs("static", exist_ok=True)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("static/confusion_matrix.png")
plt.close()

os.makedirs("artifacts", exist_ok=True)
pickle.dump(model, open("artifacts/sentiment_model.pkl", "wb"))

print("✅ Model saved: artifacts/sentiment_model.pkl")
print("✅ Confusion matrix saved: static/confusion_matrix.png")

print("\nManual test:")
tests = [
    "this movie is very bad",
    "worst movie ever",
    "boring and terrible film",
    "this movie is amazing",
    "excellent and wonderful movie"
]

for text in tests:
    pred = model.predict([clean_text(text)])[0]
    print(text, "=>", "Positive" if pred == 1 else "Negative")
    