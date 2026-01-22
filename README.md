# Modelo de Predição de Risco Jurídico (Planos de Saúde) 🏥⚖️

Este projeto utiliza Machine Learning e Processamento de Linguagem Natural (NLP) para prever o risco de judicialização de reclamações de planos de saúde, utilizando dados da ANS (Agência Nacional de Saúde Suplementar).

## 🎯 Objetivo
Identificar reclamações com alta probabilidade de não serem resolvidas administrativamente (NIP), sinalizando potenciais processos judiciais.

## 🛠️ Tecnologias
*   **Python 3.10+**
*   **XGBoost** (Classificação de risco)
*   **Scikit-Learn** (TF-IDF, Pipelines)
*   **Pandas & NumPy** (Manipulação de dados)
*   **Matplotlib & Seaborn** (Visualização)

## 📂 Estrutura
*   `src/`: Scripts de ETL, processamento e modelagem.
*   `data/`: Dados brutos e processados (Synthetic fallback incluído).
*   `models/`: Modelos treinados (`xgb_model.pkl`) e vetorizadores.
*   `notebooks/`: Análises exploratórias.

## 🚀 Como Executar

1.  **Clone o repositório:**
    ```bash
    git clone https://github.com/Regijr94/health-litigation-predictor.git
    cd health-litigation-predictor
    ```

2.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Execute o Pipeline:**
    ```bash
    # 1. Carregar Dados (ANS ou Sintéticos)
    python src/data_loader.py
    
    # 2. Análise Exploratória
    python src/eda.py
    
    # 3. Engenharia de Features
    python src/feature_engineering.py
    
    # 4. Treinar Modelo (XGBoost)
    python src/train_model.py
    ```

## 📊 Resultados (Preliminares)
O modelo atual utiliza **XGBoost** para classificar o risco baseando-se no texto da reclamação. As principais palavras-chave indicadoras de risco são identificadas automaticamente (ex: "liminar", "urgência", "negativa").

---
Desenvolvido com ❤️ por [Seu Nome]
