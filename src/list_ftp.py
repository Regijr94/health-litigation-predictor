from ftplib import FTP
import sys

def list_ftp():
    host = "ftp.dadosabertos.ans.gov.br"
    print(f"Connecting to {host}...")
    try:
        ftp = FTP(host)
        ftp.login()
        print("Logged in successfully.")
        
        # Try to find the NIP folder
        print("Listing root...")
        root_files = ftp.nlst()
        print("Root files:", root_files)
        
        # Navigate if possible
        target_path = "FTP/Dados_Abertos/Consumidor"
        print(f"Trying to cwd to {target_path}...")
        try:
            ftp.cwd(target_path)
            print(f"In {target_path}. Listing...")
            files = ftp.nlst()
            print("Files:", files)
            
            # Look for NIP folder
            nip_folder = [f for f in files if "NIP" in f]
            if nip_folder:
                print(f"Found NIP folder: {nip_folder[0]}")
                ftp.cwd(nip_folder[0])
                print("Listing NIP folder...")
                nip_files = ftp.nlst()
                print("NIP Files:", nip_files)
        except Exception as e:
            print(f"Navigation error: {e}")

        ftp.quit()
    except Exception as e:
        print(f"FTP Connection Error: {e}")

if __name__ == "__main__":
    list_ftp()
