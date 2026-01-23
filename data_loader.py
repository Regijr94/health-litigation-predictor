import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(test_size=0.2, random_state=42):
    """
    Carrega o dataset Breast Cancer, realiza a divisão treino/teste e normaliza os dados.
    
    Por que normalizar?
    Redes neurais usam Gradiente Descendente para otimizar os pesos. Se as features
    tiverem escalas muito diferentes (ex: uma vai de 0 a 1 e outra de 0 a 1000),
    a otimização será instável e lenta. O StandardScaler coloca todas as features
    com média 0 e desvio padrão 1, facilitando a convergência do modelo.
    """
    
    # 1. Carregamento dos dados brutos
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names
    
    print(f"Dataset carregado: {X.shape[0]} amostras, {X.shape[1]} features.")
    print(f"Classes: {target_names}")
    
    # 2. Divisão Treino e Teste
    # É fundamental separar dados que o modelo NUNCA viu para avaliar sua performance real.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # stratify=y garante que a proporção de classes (maligno/benigno) seja mantida nos dois conjuntos.

    # 3. Normalização (Scaling)
    scaler = StandardScaler()
    
    # Ajustamos o scaler APENAS nos dados de treino para evitar "Data Leakage" (vazamento de dados).
    # O modelo não pode saber nada sobre a distribuição dos dados de teste.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    # Teste rápido se executado diretamente
    X_tr, X_te, y_tr, y_te, _ = load_and_preprocess_data()
    print("Shape Treino:", X_tr.shape)
    print("Shape Teste:", X_te.shape)
    print("Exemplo de dados normalizados (primeira linha):", X_tr[0][:5])
