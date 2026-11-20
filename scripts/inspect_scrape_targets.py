import requests
import json

records = ['14637544', '4081054', '14764535']
for rec in records:
    url = f"https://zenodo.org/api/records/{rec}"
    try:
        r = requests.get(url, timeout=10)
        data = r.json()
        title = data.get('metadata', {}).get('title', 'No Title')
        files = data.get('files', [])
        print(f"Zenodo {rec}: '{title}' ({len(files)} files)")
        for f in files[:5]:
            sz = f.get('size', 0) / (1024 * 1024)
            print(f"   - {f.get('key')} ({sz:.1f} MB) -> {f.get('links', {}).get('self')}")
    except Exception as e:
        print(f"Zenodo {rec}: error {e}")
