import os
import sys
from pathlib import Path
import requests
from bs4 import BeautifulSoup

def download_file_from_google_drive(file_id: str, destination: Path):
    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()
    response = session.get(URL, params={'id': file_id}, stream=True, timeout=20)
    
    token = None
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            token = value
            break
            
    if token:
        params = {'id': file_id, 'confirm': token}
        response = session.get(URL, params=params, stream=True, timeout=30)
    else:
        soup = BeautifulSoup(response.text, 'html.parser')
        form = soup.find('form')
        if form:
            action = form.get('action')
            inputs = {inp.get('name'): inp.get('value') for inp in form.find_all('input') if inp.get('name')}
            response = session.get(action, params=inputs, stream=True, timeout=30)

    CHUNK_SIZE = 1024 * 1024  # 1 MB
    destination.parent.mkdir(parents=True, exist_ok=True)
    
    total_bytes = 0
    print(f"Downloading to {destination}...")
    with open(destination, "wb") as f:
        for chunk in response.iter_content(CHUNK_SIZE):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)
                if total_bytes % (10 * 1024 * 1024) == 0:
                    print(f"  Downloaded: {total_bytes / (1024*1024):.1f} MB")
                    
    print(f"Done! Total size: {total_bytes / (1024*1024):.2f} MB")
    return destination.exists() and total_bytes > 1000

if __name__ == "__main__":
    dest = Path("data/downloads/physformer_p10.zip")
    success = download_file_from_google_drive("1n1TpMQfU-OkZdJglEJyFp-vGo9JXbgsT", dest)
    print("Success:", success)
