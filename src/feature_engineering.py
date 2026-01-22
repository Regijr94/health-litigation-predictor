import pandas as pd
import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import re
import unicodedata

# Ensure data loader is importable
try:
    from src.data_loader import load_data
except ImportError:
    from data_loader import load_data

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Normalize unicode to ASCII
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
    # Lowercase
    text = text.lower()
    # Remove special chars but keep some that might be relevant? actually remove most
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_feature_engineering():
    print("Loading data...")
    df = load_data()
    if df is None:
        return

    # Target Variable: 'Desfecho' (Resolvida vs Não Resolvida)
    # If not present (e.g. real data might have different name), infer from Situacao
    if 'Desfecho' not in df.columns:
        print("Column 'Desfecho' not found. Creating proxy from 'Situação'...")
        # Dictionary based on ANS data knowledge
        # Example: 'Finalizada' w/ specific sub-status. 
        # For now, simplistic approximation if only 'Situacao' exists
        target_map = {
            'Finalizada': 0, # Assume resolved? Warning: this is risky without data dictionary
            'Em Análise': -1, # Ignore
            'Cancelada': 1 # Maybe?
        }
        # In synthetic data we have 'Desfecho'
        # Let's fallback to 'Situação' mapping if needed, but synthetic has it.
        pass

    # Filter rows where target is defined
    # We want to predict if it will contain "Não Resolvida" risks
    # Let's assume 'Não Resolvida' = 1 (Risk), 'Resolvida' = 0 (No Risk)
    
    # Synthetic data has 'Desfecho': 'Resolvida', 'Não Resolvida'
    if 'Desfecho' in df.columns:
        df = df[df['Desfecho'].isin(['Resolvida', 'Não Resolvida'])]
        df['target'] = df['Desfecho'].map({'Não Resolvida': 1, 'Resolvida': 0})
    else:
        print("Critical: Target variable logic needs adjustment for real data.")
        return

    print(f"Data after filtering: {df.shape}")
    print("Target distribution:")
    print(df['target'].value_counts())

    # Text Preprocessing
    print("Preprocessing text...")
    # 'Descrição' is the main text column
    col_text = 'Descrição'
    if col_text not in df.columns:
        # Try finding 'desc'
        cols = [c for c in df.columns if 'desc' in c.lower()]
        if cols:
            col_text = cols[0]
    
    df['clean_text'] = df[col_text].apply(clean_text)

    # Train/Test Split
    X = df['clean_text']
    y = df['target']
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Vectorization (TF-IDF)
    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Save artifacts
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)

    with open(os.path.join(models_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)

    # Save processed datasets
    # Can interpret sparse matrix if needed, or save as pickle
    with open(os.path.join(output_dir, 'X_train.pkl'), 'wb') as f:
        pickle.dump(X_train_tfidf, f)
    with open(os.path.join(output_dir, 'X_test.pkl'), 'wb') as f:
        pickle.dump(X_test_tfidf, f)
    with open(os.path.join(output_dir, 'y_train.pkl'), 'wb') as f:
        pickle.dump(y_train, f)
    with open(os.path.join(output_dir, 'y_test.pkl'), 'wb') as f:
        pickle.dump(y_test, f)
        
    print("Feature engineering complete. Artifacts saved.")

if __name__ == "__main__":
    run_feature_engineering()
