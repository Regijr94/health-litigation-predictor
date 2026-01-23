import data_loader
import model as model_module
import train
import numpy as np

def main():
    print("--- 1. Preparando Dados ---")
    # Carrega dados já normalizados e divididos
    X_train, X_test, y_train, y_test, scaler = data_loader.load_and_preprocess_data()
    
    input_shape = (X_train.shape[1],) # (30,)
    print(f"Features de entrada: {input_shape[0]}")
    
    print("\n--- 2. Construindo o Modelo ---")
    model = model_module.build_model(input_shape)
    model.summary() # Mostra a estrutura da rede no terminal
    
    print("\n--- 3. Treinando o Modelo ---")
    # Treina o modelo e guarda o histórico para plotar depois
    history = train.train_model(model, X_train, y_train, epochs=20) # 20 épocas é suciente para teste inicial
    
    print("\n--- 4. Avaliação Final ---")
    # Avalia o modelo com dados que ele NUNCA viu (X_test)
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Loss no Teste: {loss:.4f}")
    print(f"Acurácia no Teste: {accuracy*100:.2f}%")
    
    print("\n--- 5. Visualização ---")
    # Plota os gráficos de aprendizado
    # Nota: Se estiver rodando em ambiente sem interface gráfica, o plot pode não aparecer,
    # mas o código está correto.
    try:
        train.plot_history(history)
    except Exception as e:
        print(f"Não foi possível mostrar o gráfico (provavelmente sem display): {e}")

    # Exemplo de Predição
    print("\n--- Exemplo de Predição ---")
    sample = X_test[0].reshape(1, -1) # Pega o primeiro exemplo de teste
    prediction_prob = model.predict(sample)[0][0]
    prediction_class = 1 if prediction_prob > 0.5 else 0
    ground_truth = y_test[0]
    
    print(f"Probabilidade Maligno: {prediction_prob:.4f}")
    print(f"Classe Predita: {'Maligno' if prediction_class else 'Benigno'}")
    print(f"Classe Real:    {'Maligno' if ground_truth else 'Benigno'}")

if __name__ == "__main__":
    main()
