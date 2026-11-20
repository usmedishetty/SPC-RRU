import requests
from bs4 import BeautifulSoup

session = requests.Session()
for name, fid in [("IMVIA 1 (talking)", "1rJEPoodq18DX8rMX9_lDNgjWhkFiL92w"), ("IMVIA 2 (still)", "1sJ0ucgKvQnxPz7N93AwnHJwAh0FNS-Ap")]:
    url = "https://drive.google.com/uc?export=download"
    r = session.get(url, params={"id": fid})
    soup = BeautifulSoup(r.text, "html.parser")
    form = soup.find("form")
    if form:
        action = form.get("action")
        inputs = {inp.get("name"): inp.get("value") for inp in form.find_all("input") if inp.get("name")}
        r2 = session.get(action, params=inputs, stream=True)
        sz = int(r2.headers.get("Content-Length", 0)) / 1e9
        fn = r2.headers.get("Content-Disposition")
        print(f"{name}: {sz:.2f} GB | {fn}")
    else:
        sz = int(r.headers.get("Content-Length", 0)) / 1e9
        fn = r.headers.get("Content-Disposition")
        print(f"{name} Direct: {sz:.2f} GB | {fn}")
