import pickle
import os
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

MODELS_DIR = "models"
PROCESSED_DATA_DIR = "data/processed"

def load_processed_data():
    print("Loading processed data...")
    with open(os.path.join(PROCESSED_DATA_DIR, 'X_train.pkl'), 'rb') as f:
        X_train = pickle.load(f)
    with open(os.path.join(PROCESSED_DATA_DIR, 'X_test.pkl'), 'rb') as f:
        X_test = pickle.load(f)
    with open(os.path.join(PROCESSED_DATA_DIR, 'y_train.pkl'), 'rb') as f:
        y_train = pickle.load(f)
    with open(os.path.join(PROCESSED_DATA_DIR, 'y_test.pkl'), 'rb') as f:
        y_test = pickle.load(f)
    return X_train, X_test, y_train, y_test

def train_model():
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # Train XGBoost
    print("Training XGBoost...")
    # scale_pos_weight is useful for imbalanced datasets (approx ratio of neg/pos)
    # Calculate ratio roughly if needed, or leave default for now
    model = XGBClassifier(
        n_estimators=100, 
        random_state=42, 
        use_label_encoder=False, 
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating XGBoost...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC AUC: {auc:.4f}")
    
    # Save Model
    model_path = os.path.join(MODELS_DIR, 'xgb_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")
    
    # Interpretability: Feature Importance
    with open(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
        
    feature_names = vectorizer.get_feature_names_out()
    importances = model.feature_importances_
    
    # Get top 20 features
    indices = importances.argsort()[-20:][::-1]
    
    print("\nTop 20 Features indicating risk:")
    for i in indices:
        print(f"{feature_names[i]}: {importances[i]:.4f}")
        
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.title("Top 20 Feature Importances (XGBoost)")
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.tight_layout()
    plt.savefig("reports/figures/feature_importance.png")
    print("Saved feature_importance.png")

    return model

if __name__ == "__main__":
    train_model()
