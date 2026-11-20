import urllib.request
import re
import sys

links = {
    "SCAMPS (600 GB)": "17rxxKbmEnxQMCFL6VzFjwnEBEAyPw4Ey",
    "EPMD (49 GB)": "1yXj8_mAJubXCjw3hiXvUdD7o2eQp6X7S",
    "AIVA (7 GB)": "1ElckMMw27HUD2N8k9PmAjf6ad8fqKwMN",
    "IMVIA 1": "1rJEPoodq18DX8rMX9_lDNgjWhkFiL92w",
    "IMVIA 2": "1sJ0ucgKvQnxPz7N93AwnHJwAh0FNS-Ap",
    "PhysFormer": "1n1TpMQfU-OkZdJglEJyFp-vGo9JXbgsT",
    "MCD Folder": "1ch7Tx35X0p_sbOOvUJ8sr8NGQJYOerUy",
}

for name, fid in links.items():
    url = f"https://drive.google.com/file/d/{fid}/view"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            m_title = re.search(r'<title>([^<]+)</title>', html)
            t = m_title.group(1) if m_title else "Unknown"
            print(f"[{name}] ID: {fid} | Title: {t}")
    except Exception as e:
        print(f"[{name}] ID: {fid} | Error: {e}")
