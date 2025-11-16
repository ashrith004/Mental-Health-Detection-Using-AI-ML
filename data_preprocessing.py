"""
data_preprocessing.py
Usage:
    python data_preprocessing.py --input data/raw_dataset.csv --out_dir data/processed

Expect CSV with columns: 'text' and 'label'
"""

import argparse
import os
import re
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
import string
import emoji

nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        return ''
    # remove emojis (optional keep if desired)
    text = emoji.replace_emoji(text, replace=' ')
    # lowercase
    text = text.lower()
    # remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # remove mentions and hashtags (or keep hashtags if you want)
    text = re.sub(r'@\w+|#\w+', ' ', text)
    # remove punctuation & numbers
    text = re.sub(r'[^a-z\s]', ' ', text)
    # collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # remove stopwords
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.input)
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Input CSV must contain 'text' and 'label' columns")
    df = df[['text', 'label']].dropna().reset_index(drop=True)
    print(f"Loaded {len(df)} rows")

    print("Cleaning text...")
    df['clean_text'] = df['text'].apply(clean_text)

    # optionally save cleaned text
    cleaned_csv = os.path.join(args.out_dir, 'cleaned_data.csv')
    df.to_csv(cleaned_csv, index=False)
    print(f"Saved cleaned CSV -> {cleaned_csv}")

    # Convert labels to numeric
    label_map = {lab: i for i, lab in enumerate(sorted(df['label'].unique()))}
    df['label_id'] = df['label'].map(label_map)

    # train-test split
    X = df['clean_text'].values
    y = df['label_id'].values
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"Train / Val / Test sizes: {len(X_train)} / {len(X_val)} / {len(X_test)}")

    # TF-IDF vectorizer
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_val_tfidf = tfidf.transform(X_val)
    X_test_tfidf = tfidf.transform(X_test)

    # Save vectorizer and splits as joblib
    joblib.dump(tfidf, os.path.join(args.out_dir, 'tfidf_vectorizer.pkl'))
    joblib.dump((X_train_tfidf, y_train), os.path.join(args.out_dir, 'train.pkl'))
    joblib.dump((X_val_tfidf, y_val), os.path.join(args.out_dir, 'val.pkl'))
    joblib.dump((X_test_tfidf, y_test), os.path.join(args.out_dir, 'test.pkl'))
    joblib.dump(label_map, os.path.join(args.out_dir, 'label_map.pkl'))

    print("Saved vectorizer and train/val/test splits to", args.out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to raw CSV')
    parser.add_argument('--out_dir', type=str, default='data/processed', help='Output directory')
    args = parser.parse_args()
    main(args)
