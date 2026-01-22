import requests
import json

def search_ckan():
    # Try the CKAN API endpoint which is common for dados.gov.br
    url = "https://dados.gov.br/api/3/action/package_search"
    params = {
        "q": "ANS",
        "rows": 20
    }
    print(f"Searching CKAN API: {url}...")
    try:
        response = requests.get(url, params=params, verify=False)
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                results = data['result']['results']
                print(f"Found {len(results)} datasets.")
                for res in results:
                    print("-" * 30)
                    print(f"Title: {res.get('title')}")
                    print(f"Name (Slug): {res.get('name')}")
                    # List resources
                    for r in res.get('resources', []):
                        print(f"  - Resource: {r.get('name')}")
                        print(f"  - Format: {r.get('format')}")
                        print(f"  - URL: {r.get('url')}")
            else:
                 print("API returned success=False")
        else:
            print(f"Status: {response.status_code}")
            # Try the V1 api
            print("Trying V1 API...")
            url_v1 = "https://dados.gov.br/api/publico/conjuntos-dados/busca"
            r2 = requests.get(url_v1, params={"q": "ANS"}, verify=False)
            print(f"V1 Status: {r2.status_code}")
            if r2.status_code == 200:
                 print(r2.text[:500]) # Print beginning to check structure

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    search_ckan()
