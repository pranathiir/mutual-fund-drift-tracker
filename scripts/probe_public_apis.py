"""Optional connectivity check against public AMFI / mfapi endpoints."""

import requests

from src.http_client import USER_AGENT

tests = [
    ("mfapi scheme list", "https://api.mfapi.in/mf"),
    ("mfapi single scheme", "https://api.mfapi.in/mf/119533"),
    ("AMFI NAV file", "https://portal.amfiindia.com/spages/NAVAll.txt"),
]

if __name__ == "__main__":
    for name, url in tests:
        try:
            r = requests.get(url, timeout=10, verify=True, headers={"User-Agent": USER_AGENT})
            print(f"OK  {name}: status={r.status_code}, chars={len(r.text)}")
        except Exception as e:  # noqa: BLE001
            print(f"ERR {name}: {e}")
