from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def build_model(input_shape):
    """
    Constrói a arquitetura da Rede Neural.
    
    Arquitetura escolhida: MLP (Multi-Layer Perceptron)
    
    Camadas:
    1. Dense (16 neurônios): Primeira camada oculta.
       - ativation='relu': Padrão para camadas ocultas, ajuda a aprender padrões não-lineares.
       - input_shape: Necessário na primeira camada para saber quantas features entram (30).
    
    2. Dropout (0.1): 
       - Técnica de regularização. Desliga aleatoriamente 10% dos neurônios durante o treino
         para forçar a rede a aprender caminhos robustos e evitar overfitting (decorar os dados).
    
    3. Dense (8 neurônios): Segunda camada oculta para refinar os padrões aprendidos.
    
    4. Dense (1 neurônio): Camada de saída.
       - activation='sigmoid': Essencial para classificação binária. 
         Transforma o valor final em uma probabilidade entre 0 (Benigno) e 1 (Maligno).
    """
    model = Sequential([
        Dense(16, activation='relu', input_shape=input_shape),
        Dropout(0.1),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid') 
    ])
    
    # Compilação do Modelo
    # - optimizer='adam': Otimizador adaptativo muito popular e eficiente.
    # - loss='binary_crossentropy': A função de perda correta para saídas sim/não (binárias).
    # - metrics=['accuracy']: Para monitorarmos a porcentagem de acertos.
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model
