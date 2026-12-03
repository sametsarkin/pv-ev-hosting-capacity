"""OpenDSS resmi test şebekelerini (dss-extensions/electricdss-tst aynası) data/networks altına indirir."""
from pathlib import Path
import requests

API = "https://api.github.com/repos/dss-extensions/electricdss-tst/contents/Version8/Distrib/IEEETestCases"
RAW = "https://raw.githubusercontent.com/dss-extensions/electricdss-tst/master/Version8/Distrib/IEEETestCases"
ROOT = Path(__file__).resolve().parents[1] / "data" / "networks"


def indir_klasor(rel: str, hedef: Path) -> None:
    hedef.mkdir(parents=True, exist_ok=True)
    for it in requests.get(f"{API}/{rel}", timeout=60).json():
        if it["type"] == "dir":
            indir_klasor(f"{rel}/{it['name']}", hedef / it["name"])
        else:
            dosya = hedef / it["name"]
            if not dosya.exists():
                dosya.write_bytes(requests.get(it["download_url"], timeout=120).content)


if __name__ == "__main__":
    indir_klasor("13Bus", ROOT / "IEEE13")
    (ROOT / "IEEELineCodes.DSS").write_bytes(requests.get(f"{RAW}/IEEELineCodes.DSS", timeout=60).content)
    indir_klasor("LVTestCase", ROOT / "EuropeanLV")
    for d in sorted(p for p in ROOT.rglob("*") if p.is_dir()):
        print(d.relative_to(ROOT), len(list(d.glob("*.*"))), "dosya")
