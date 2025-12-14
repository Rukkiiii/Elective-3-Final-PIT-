# train_model.py
import pandas as pd
import numpy as np
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

# Class index to label mapping
CLASS_MAPPING = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "SciTech",
}

def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = " ".join(text.split())
    return text

def load_and_prepare_data(csv_path="test.csv"):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    # combine Title + Description
    df["Title"] = df["Title"].astype(str)
    df["Description"] = df["Description"].astype(str)
    df["text"] = df["Title"] + " " + df["Description"]

    # map numeric label to string label
    df["label"] = df["Class Index"].map(CLASS_MAPPING)

    # drop rows with missing labels
    df = df.dropna(subset=["label"])

    print("Preprocessing text...")
    df["text"] = df["text"].apply(preprocess_text)

    # remove empty texts
    df = df[df["text"].str.len() > 0]

    print(f"Loaded {len(df)} samples")
    print("Label distribution:")
    print(df["label"].value_counts())

    return df["text"], df["label"]

def train_models():
    X, y = load_and_prepare_data("dataset/test.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    print("Creating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"TF-IDF features created: {X_train_tfidf.shape[1]}")

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=42, C=1.0, solver="lbfgs"
        ),
        "LinearSVC": LinearSVC(random_state=42),
        "MultinomialNB": MultinomialNB(),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

    best_model_name = None
    best_model = None
    best_f1 = -1.0

    for name, model in models.items():
        print("=" * 60)
        print(f"Training {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")

        print(f"{name} Accuracy: {acc:.4f}")
        print(f"{name} F1-macro: {f1:.4f}")
        print("Classification report:")
        print(classification_report(y_test, y_pred))

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    print("=" * 60)
    print(f"Best model: {best_model_name} with F1-macro = {best_f1:.4f}")

    # save best model, vectorizer and label mapping
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open("labelmapping.pkl", "wb") as f:
        pickle.dump(CLASS_MAPPING, f)

    print("Model saved successfully!")
    print("Files created: model.pkl, vectorizer.pkl, labelmapping.pkl")

if __name__ == "__main__":
    train_models()
