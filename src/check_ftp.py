from ftplib import FTP

def check_ftp():
    host = "ftp.dadosabertos.ans.gov.br"
    print(f"Connecting to {host}...")
    try:
        ftp = FTP(host)
        ftp.login() # Anonymous login
        print("Logged in.")
        
        path = "/FTP/Dados_Abertos/Consumidor/Demandas_Consumidor_NIP/"
        print(f"Changing to {path}...")
        try:
            ftp.cwd(path)
            print("Directory listing:")
            files = ftp.nlst()
            for f in files:
                print(f)
        except Exception as e:
            print(f"Failed to change dir: {e}")
            # Try listing root to explore
            print("Listing root /FTP/Dados_Abertos/Consumidor/ ...")
            try:
                ftp.cwd("/FTP/Dados_Abertos/Consumidor/")
                print(ftp.nlst())
            except:
                pass

        ftp.quit()
    except Exception as e:
        print(f"FTP Error: {e}")

if __name__ == "__main__":
    check_ftp()
