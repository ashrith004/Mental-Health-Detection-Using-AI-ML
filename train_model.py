"""
train_model.py
Usage:
    python train_model.py --data_dir data/processed --out_dir models
"""

import os
import joblib
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV
import warnings
warnings.filterwarnings("ignore")

def train_classical(X_train, y_train, X_val, y_val):
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    preds = lr.predict(X_val)
    f1 = f1_score(y_val, preds, average='weighted')
    print("LR F1 (weighted):", f1)

    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_val)
    f1_rf = f1_score(y_val, preds_rf, average='weighted')
    print("RF F1 (weighted):", f1_rf)

    best_model = lr if f1 >= f1_rf else rf
    return best_model, {'lr_f1': f1, 'rf_f1': f1_rf}

def evaluate_and_save(model, X_test, y_test, out_dir, name_prefix='model'):
    preds = model.predict(X_test)
    print("Test Classification Report:")
    print(classification_report(y_test, preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, f'{name_prefix}.joblib')
    joblib.dump(model, model_path)
    print("Saved model ->", model_path)
    return model_path

def main(args):
    processed = args.data_dir
    tfidf = joblib.load(os.path.join(processed, 'tfidf_vectorizer.pkl'))
    X_train_tfidf, y_train = joblib.load(os.path.join(processed, 'train.pkl'))
    X_val_tfidf, y_val = joblib.load(os.path.join(processed, 'val.pkl'))
    X_test_tfidf, y_test = joblib.load(os.path.join(processed, 'test.pkl'))
    label_map = joblib.load(os.path.join(processed, 'label_map.pkl'))

    best_model, scores = train_classical(X_train_tfidf, y_train, X_val_tfidf, y_val)
    print("Validation Scores:", scores)

    saved = evaluate_and_save(best_model, X_test_tfidf, y_test, args.out_dir, name_prefix='best_classical_model')

    # Optional: DistilBERT fine-tune (guarded)
    if args.finetune_transformer:
        try:
            from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
            import torch
            print("Starting DistilBERT fine-tuning (this requires GPU for speed)...")
            # load raw texts (we saved cleaned CSV earlier)
            import pandas as pd
            df = pd.read_csv(os.path.join(args.data_dir, '..', 'cleaned_data.csv')) if os.path.exists(os.path.join(args.data_dir, '..', 'cleaned_data.csv')) else None
            if df is None:
                print("Cleaned data not found for transformer training. Skipping.")
            else:
                # Create dataset splits from label ids - for brevity using a small example
                tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
                # Convert to torch datasets etc. (left as future extension)
                print("Transformer training block present, but detailed code is omitted here due to environment constraints.")
        except Exception as e:
            print("Transformer fine-tune skipped:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--out_dir', type=str, default='models')
    parser.add_argument('--finetune_transformer', action='store_true', help='Attempt to fine-tune transformer (optional)')
    args = parser.parse_args()
    main(args)
