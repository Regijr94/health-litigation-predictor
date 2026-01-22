import requests
import json

def search_datasets(query):
    url = "https://dados.gov.br/api/publico/conjuntos-dados/busca"
    params = {
        "q": query,
        "pagina": 1,
        "registrosPorPagina": 10
    }
    print(f"Searching API: {url} with query '{query}'...")
    try:
        response = requests.get(url, params=params, verify=False) # verify=False because sometimes gov certs are tricky
        if response.status_code == 200:
            data = response.json()
            # The structure might vary, let's look for 'conjuntosDados' or similar
            # Printing keys to debug structure if needed, but let's assume standard structure first
            results = data.get('conjuntosDados', [])
            if not results:
                 # Try another structure if empty, some APIs return list directly or inside 'results'
                 results = data.get('results', [])
            
            print(f"Found {len(results)} results.")
            for item in results:
                print(f"Title: {item.get('titulo')}")
                print(f"Slug: {item.get('slug')}") # This is what we need
                print(f"ID: {item.get('id')}")
                print("-" * 30)
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Exception: {e}")

if __name__ == "__main__":
    search_datasets("demandas consumidores ans")
    print("\n--- Trying 'NIP' ---")
    search_datasets("NIP")
