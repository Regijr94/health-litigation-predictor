import matplotlib.pyplot as plt

def train_model(model, X_train, y_train, epochs=50, batch_size=32, validation_split=0.2):
    """
    Executa o treinamento do modelo.
    
    Parâmetros:
    - epochs: Quantas vezes a rede verá o dataset inteiro.
    - batch_size: Quantos exemplos processar antes de atualizar os pesos (32 é um padrão comum).
    - validation_split: 20% dos dados de TREINO serão usados para validar durante o treino
      (diferente do conjunto de teste final). Serve para monitorar overfitting em tempo real.
    """
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1
    )
    return history

def plot_history(history):
    """
    Plota gráficos de Loss (Perda) e Acurácia ao longo das épocas.
    Isso nos ajuda a ver se o modelo está aprendendo ou se estagnou.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_range = range(len(acc))
    
    plt.figure(figsize=(12, 4))
    
    # Gráfico de Acurácia
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Treino Accuracy')
    plt.plot(epochs_range, val_acc, label='Validação Accuracy')
    plt.legend(loc='lower right')
    plt.title('Acurácia: Treino vs Validação')
    
    # Gráfico de Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Treino Loss')
    plt.plot(epochs_range, val_loss, label='Validação Loss')
    plt.legend(loc='upper right')
    plt.title('Loss: Treino vs Validação')
    
    plt.show()
