import os
import requests
import zipfile
import io
import pandas as pd
import sys

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

DATASET_SLUG = "demandas-dos-consumidores-reclamacoes-de-beneficiarios"
API_URL = f"https://dados.gov.br/api/publico/conjuntos-dados/{DATASET_SLUG}"

def generate_synthetic_data():
    print("Generating synthetic data for development...")
    import numpy as np
    
    n_samples = 1000
    data = {
        'ID': range(1, n_samples + 1),
        'Data': pd.date_range(start='2024-01-01', periods=n_samples, freq='D'),
        'Operadora': np.random.choice(['Saude A', 'Saude B', 'Saude C'], n_samples),
        'Tema': np.random.choice(['Cobertura', 'Reajuste', 'Cancelamento', 'Rede Credenciada'], n_samples),
        'Natureza': np.random.choice(['Assistencial', 'Não Assistencial'], n_samples),
        'Situação': np.random.choice(['Finalizada', 'Em Análise', 'Cancelada'], n_samples),
        'Descrição': [
            f"Reclamação sobre {t} da operadora. " + np.random.choice([
                "Não consegui atendimento.", "Demora na autorização.", "Cobrança indevida.", "Médico descredenciado."
            ]) for t in np.random.choice(['cobertura', 'mensalidade', 'contrato'], n_samples)
        ]
    }
    
    # Create target variable logic for correlation
    # 'Finalizada' -> more likely Resolved?
    # Let's add a 'Desfecho' column which might be the target
    data['Desfecho'] = np.where(
        data['Situação'] == 'Finalizada', 
        np.random.choice(['Resolvida', 'Não Resolvida'], n_samples, p=[0.7, 0.3]),
        'Em Análise'
    )
    
    df = pd.DataFrame(data)
    filename = os.path.join(DATA_DIR, "demandas_synthetic.csv")
    df.to_csv(filename, index=False, sep=';', encoding='utf-8')
    print(f"Saved synthetic data to {filename}")
    return True

def get_dataset_url():
    print(f"Fetching metadata from {API_URL}...")
    try:
        response = requests.get(API_URL, timeout=10)
        if response.status_code != 200:
            print(f"Failed to fetch metadata. Status: {response.status_code}")
            return None
        
        data = response.json()
        resources = data.get('recursos', [])
        
        target_resource = None
        for res in resources:
            fmt = res.get('formato', '').lower()
            if 'csv' in fmt or 'zip' in fmt:
                target_resource = res
                break 
        
        if target_resource:
            return target_resource.get('url')
            
    except Exception as e:
        print(f"Error fetching metadata: {e}")
    return None

def download_and_extract_data():
    url = get_dataset_url()
    if not url:
        print("Could not find dataset URL automatically.")
        return generate_synthetic_data()
    
    print(f"Downloading from {url}...")
    try:
        r = requests.get(url, stream=True)
        r.raise_for_status()
        
        content_type = r.headers.get('content-type', '')
        if 'zip' in content_type or url.endswith('.zip'):
            z = zipfile.ZipFile(io.BytesIO(r.content))
            z.extractall(DATA_DIR)
            print(f"Extracted to {DATA_DIR}")
        else:
            filename = os.path.join(DATA_DIR, "demandas.csv")
            with open(filename, 'wb') as f:
                f.write(r.content)
            print(f"Saved to {filename}")
            
        return True
    except Exception as e:
        print(f"Error downloading: {e}")
        return generate_synthetic_data()

def load_data():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    if not files:
        print("No CSV file found in data dir.")
        return None
    
    # Prefer non-synthetic if available
    real_files = [f for f in files if 'synthetic' not in f]
    file_path = os.path.join(DATA_DIR, real_files[0] if real_files else files[0])
    
    print(f"Loading {file_path}...")
    try:
        df = pd.read_csv(file_path, sep=';', encoding='utf-8', on_bad_lines='skip')
    except UnicodeDecodeError:
        print("UTF-8 failed, trying Latin1...")
        df = pd.read_csv(file_path, sep=';', encoding='latin1', on_bad_lines='skip')
        
    print(f"Loaded DataFrame with shape: {df.shape}")
    return df

if __name__ == "__main__":
    if download_and_extract_data():
        df = load_data()
        if df is not None:
             print("Data loading successful!")
             pass # Head is printed in EDA
        else:
             sys.exit(1)
    else:
        sys.exit(1)
