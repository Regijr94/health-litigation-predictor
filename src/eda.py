import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from data_loader import load_data, DATA_DIR

def perform_eda():
    df = load_data()
    if df is None:
        print("Data not found. Please run data_loader.py first.")
        return

    print("--- Dataset Info ---")
    print(df.info())
    print("\n--- First 5 rows ---")
    print(df.head())

    # Check for target variable candidates
    # Common columns in ANS NIP data: 'Situação', 'Natureza', 'Tema', 'Descrição'
    print("\n--- Columns ---")
    print(df.columns.tolist())

    # Create visualisations directory
    os.makedirs("reports/figures", exist_ok=True)

    # Analyze Target Variable
    target_col = 'Situação' # Adjust based on actual column name
    if target_col not in df.columns:
        # Try to find a similar column
        candidates = [c for c in df.columns if 'situacao' in c.lower() or 'status' in c.lower()]
        if candidates:
            target_col = candidates[0]
            print(f"Using '{target_col}' as target column.")
        else:
            print(f"Target column '{target_col}' not found.")
            return

    plt.figure(figsize=(10, 6))
    df[target_col].value_counts().plot(kind='bar')
    plt.title(f'Distribution of {target_col}')
    plt.tight_layout()
    plt.savefig("reports/figures/target_distribution.png")
    print("Saved target_distribution.png")

    # Analyze 'Natureza' or 'Tema'
    theme_col = 'Natureza' # or Tema
    if theme_col in df.columns:
        plt.figure(figsize=(12, 8))
        df[theme_col].value_counts().head(10).plot(kind='barh')
        plt.title(f'Top 10 {theme_col}')
        plt.tight_layout()
        plt.savefig("reports/figures/theme_distribution.png")
        print("Saved theme_distribution.png")

    # Missing values
    missing = df.isnull().sum()
    print("\n--- Missing Values ---")
    print(missing[missing > 0])

    return df

if __name__ == "__main__":
    perform_eda()
