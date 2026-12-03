"""PVGIS tabanlı PV üretim profilleri.

PVGIS 'seriescalc' servisinden 1 kWp sistem için saatlik AC güç [W] alınır, yerel diskte
önbelleğe yazılır, UTC'den yerel saate (Türkiye, UTC+3, yaz saati yok) çevrilir ve
1 dakikalık çözünürlüğe doğrusal enterpolasyonla indirgenir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from ortak import VERI

PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
SEHIRLER = {"Ankara": (39.93, 32.86)}
UTC_FARK_SAAT = 3


def pvgis_indir(sehir: str = "Ankara", yil: int = 2023, kayip: float = 14.0) -> pd.Series:
    """1 kWp sistem için saatlik AC güç [kW/kWp], yerel saat indeksli. Sonuç önbelleğe alınır."""
    klasor = VERI / "pv"
    klasor.mkdir(parents=True, exist_ok=True)
    dosya = klasor / f"pvgis_{sehir.lower()}_{yil}.csv"
    if not dosya.exists():
        lat, lon = SEHIRLER[sehir]
        params = dict(lat=lat, lon=lon, pvcalculation=1, peakpower=1, loss=kayip,
                      startyear=yil, endyear=yil, optimalangles=1, outputformat="json")
        d = requests.get(PVGIS_URL, params=params, timeout=180).json()
        df = pd.DataFrame(d["outputs"]["hourly"])
        df["zaman_utc"] = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
        mnt = d["inputs"]["mounting_system"]["fixed"]
        df.attrs = {"egim": mnt["slope"]["value"], "azimut": mnt["azimuth"]["value"]}
        df[["zaman_utc", "P", "G(i)", "T2m"]].to_csv(dosya, index=False)
        (klasor / f"pvgis_{sehir.lower()}_{yil}_girdiler.txt").write_text(str(d["inputs"]), encoding="utf-8")
    df = pd.read_csv(dosya, parse_dates=["zaman_utc"])
    # PVGIS zaman damgası saatin :10'unu gösterir; saat başına yuvarla, yerel saate kaydır
    zaman = df["zaman_utc"].dt.floor("h") + pd.Timedelta(hours=UTC_FARK_SAAT)
    s = pd.Series(df["P"].values / 1000.0, index=zaman, name="P_kW_per_kWp")
    # Kaydırma sonucu yılın sonuna taşan ilk 3 saat (gece) yılın başına sarılır
    s.index = s.index.map(lambda t: t.replace(year=yil) if t.year != yil else t)
    return s.sort_index()


def gunluk_1dk(saatlik: pd.Series, gun: pd.Timestamp | str) -> np.ndarray:
    """Seçilen günün 1440 noktalı [kW/kWp] profili.

    Saatlik değer saat aralığının ortalaması kabul edilir ve saat ortasına yerleştirilip
    doğrusal enterpolasyon yapılır; negatif değerler sıfırlanır.
    """
    gun = pd.Timestamp(gun).normalize()
    pencere = saatlik[gun - pd.Timedelta(hours=1): gun + pd.Timedelta(hours=24)]
    x = (pencere.index - gun).total_seconds() / 60 + 30
    return np.clip(np.interp(np.arange(1440), x, pencere.values), 0, None)


def temsili_gunler(saatlik: pd.Series) -> dict[str, pd.Timestamp]:
    """Her mevsim için en yüksek üretimli (açık gün) ve medyan gün."""
    gunluk = saatlik.resample("D").sum()
    mevsimler = {"kis": [12, 1, 2], "ilkbahar": [3, 4, 5], "yaz": [6, 7, 8], "sonbahar": [9, 10, 11]}
    sonuc = {}
    for ad, aylar in mevsimler.items():
        g = gunluk[gunluk.index.month.isin(aylar)]
        sonuc[f"{ad}_acik"] = g.idxmax()
        sonuc[f"{ad}_medyan"] = (g - g.median()).abs().idxmin()
    return sonuc
