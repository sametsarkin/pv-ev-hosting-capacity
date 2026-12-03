"""Ek analiz 2 – Azaltım stratejilerinin tekno-ekonomik karşılaştırması.

A) Yıllık kısma: Volt-Watt içeren stratejiler (S3, S6) için PV-tek durumda, seçilen
   penetrasyonlarda 2023 yılının 365 günü (PVGIS saatlik → 1 dk → 15 dk) çözülür ve yıllık
   kısılan PV enerjisi oranı hesaplanır. Temsili ilkbahar açık günü en kötü durumdur; yıllık
   oran gerçek gelir kaybını temsil eder.
B) Maliyet: her stratejinin yatırımı (CRF ile yıllıklandırılmış) ve yıllık kısma kaybı,
   temel duruma göre eklenen HC'ye bölünür:
     PV     → € / (eklenen kWp · yıl)
     EV     → € / (eklenen EV · yıl)
     PV+EV  → € / (eklenen PV+EV konutu · yıl)
   Maliyet varsayımları düşük / temel / yüksek olarak verilir (KAYNAKLAR.md [M1]–[M5]).

Çıktılar: results/tekno_ekonomik/yillik_kisma.csv, results/tekno_ekonomik_ozet.csv
"""
import importlib
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hc_motor import Ayarlar, Sebeke, _ortalama15
from ortak import SONUC
from pv_profil import gunluk_1dk, pvgis_indir

KLASOR = SONUC / "tekno_ekonomik"
N_TOHUM = 20
K_YILLIK = [16, 30, 36, 54]          # %29, %54,5, %65,5, %98 PV
N_KONUT = 55
ORT_KWP = 4.0                        # 3/4/5 kWp, olasılık 0,3/0,4/0,3

# --- maliyet varsayımları (EUR, 2025) : (düşük, temel, yüksek) ----------------------------
FAIZ = 0.08
MALIYET = {
    "batarya_eur_kwh": (400, 711, 800),       # [M1] EUPD Research, 2025 2. yarı ort. satış fiyatı
    "akilli_sarj_eur": (0, 300, 600),         # [M2] akıllı / basit şarj cihazı fiyat farkı
    "inverter_ayar_eur": (0, 0, 50),          # [M3] IEEE 1547-2018 uyumlu inverterde ayar
    "oltc_eur": (8000, 15000, 30000),         # [M4] OLTC'li dağıtım trafosu ek maliyeti (varsayım)
    "enerji_eur_mwh": (40, 60, 120),          # [M5] kısılan enerjinin değeri (PTF … perakende)
}
OMUR = {"batarya": 12, "akilli_sarj": 10, "inverter_ayar": 15, "oltc": 30}

# Strateji → yatırım kalemleri ve kısma içerip içermediği
BILESEN = {
    "S1": ["akilli_sarj"], "S2": ["inverter_ayar"], "S3": ["inverter_ayar"], "S4": ["oltc"],
    "S5": ["batarya"], "S5b": ["batarya"], "S5c": ["batarya"],
    "S6": ["akilli_sarj", "inverter_ayar", "oltc"],
}

_S: Sebeke | None = None
_PROFIL: dict | None = None


def yillik_profiller() -> dict[int, np.ndarray]:
    saatlik = pvgis_indir()
    gunler = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    return {i: _ortalama15(gunluk_1dk(saatlik, g)) for i, g in enumerate(gunler)}


def _baslat(ayar: dict):
    global _S, _PROFIL
    _S = Sebeke(Ayarlar(**ayar))
    _PROFIL = yillik_profiller()


def _coz(gorev):
    pv, tohum, gun = gorev
    _S.pv_profil = _PROFIL[gun]
    r = _S.senaryo(pv, 0.0, tohum)
    return dict(k=round(pv * N_KONUT), tohum=tohum, gun=gun, pv_enerji_kwh=r["pv_enerji_kwh"],
                kisilan_enerji_kwh=r["kisilan_enerji_kwh"], vmax=r["vmax"], hat_maks=r["hat_maks"])


def yillik_kisma() -> pd.DataFrame:
    dosya = KLASOR / "yillik_kisma.csv"
    if dosya.exists():
        return pd.read_csv(dosya)
    a6 = importlib.import_module("06_azaltim_stratejileri")
    parcalar = []
    for kod in ("S3", "S6"):
        ayar = a6.STRATEJILER[kod][1]
        gorevler = [(k / N_KONUT, t, g) for k in K_YILLIK for t in range(N_TOHUM) for g in range(365)]
        t0 = time.time()
        with Pool(12, initializer=_baslat, initargs=(vars(ayar),)) as havuz:
            df = pd.DataFrame(havuz.map(_coz, gorevler, chunksize=40))
        print(f"[{kod}] {len(gorevler)} senaryo {time.time() - t0:.0f} s", flush=True)
        df["strateji"] = kod
        parcalar.append(df)
    df = pd.concat(parcalar)
    df.to_csv(dosya, index=False, float_format="%.4f")
    return df


def crf(omur: int) -> float:
    return FAIZ * (1 + FAIZ) ** omur / ((1 + FAIZ) ** omur - 1)


def ekonomi(kisma: pd.DataFrame) -> pd.DataFrame:
    ozet = pd.read_csv(SONUC / "azaltim_ozet.csv").set_index(["strateji", "durum"]).HC_yuzde
    kwh_kwp = pvgis_indir().sum()                                    # yıllık özgül üretim
    # Yıllık kısma oranı: penetrasyona göre doğrusal enterpolasyon
    oran = (kisma.groupby(["strateji", "k"])[["kisilan_enerji_kwh", "pv_enerji_kwh"]].sum()
            .pipe(lambda d: d.kisilan_enerji_kwh / d.pv_enerji_kwh))
    satirlar = []
    for kod, kalemler in BILESEN.items():
        for durum in ("PV", "EV", "PV+EV"):
            hc, hc0 = ozet[(kod, durum)], ozet[("S0", durum)]
            artis = hc - hc0
            n_pv = hc / 100 * N_KONUT if durum != "EV" else 0
            n_ev = hc / 100 * N_KONUT if durum != "PV" else 0
            if kod in ("S1", "S6") and durum == "PV":
                n_ev = 0                     # PV-tek durumda EV yok: akıllı şarj maliyeti yok
            kurulu_kwp = n_pv * ORT_KWP
            kisma_orani = (np.interp(hc / 100 * N_KONUT, oran[kod].index, oran[kod].values)
                           if kod in ("S3", "S6") and durum != "EV" else 0.0)
            kisma_mwh = kisma_orani * kurulu_kwp * kwh_kwp / 1000
            for senaryo, j in (("dusuk", 0), ("temel", 1), ("yuksek", 2)):
                m = {k: v[j] for k, v in MALIYET.items()}
                yatirim = {
                    "batarya": m["batarya_eur_kwh"] * 10.0 * n_pv,
                    "akilli_sarj": m["akilli_sarj_eur"] * n_ev,
                    "inverter_ayar": m["inverter_ayar_eur"] * n_pv,
                    "oltc": m["oltc_eur"],
                }
                yillik_yatirim = sum(yatirim[k] * crf(OMUR[k]) for k in kalemler)
                yillik_kisma = kisma_mwh * m["enerji_eur_mwh"]
                toplam = yillik_yatirim + yillik_kisma
                birim = {"PV": artis / 100 * N_KONUT * ORT_KWP, "EV": artis / 100 * N_KONUT,
                         "PV+EV": artis / 100 * N_KONUT}[durum]
                satirlar.append(dict(
                    strateji=kod, durum=durum, senaryo=senaryo, HC=hc, HC_artis_puan=artis,
                    eklenen_birim=birim, yillik_kisma_orani_yuzde=100 * kisma_orani,
                    yatirim_eur=sum(yatirim[k] for k in kalemler),
                    yillik_yatirim_eur=yillik_yatirim, yillik_kisma_eur=yillik_kisma,
                    yillik_toplam_eur=toplam,
                    eur_birim_yil=toplam / birim if birim > 0.5 else np.nan))
    df = pd.DataFrame(satirlar)
    df.to_csv(SONUC / "tekno_ekonomik_ozet.csv", index=False, float_format="%.2f")
    return df


if __name__ == "__main__":
    KLASOR.mkdir(exist_ok=True)
    kisma = yillik_kisma()
    print(kisma.groupby(["strateji", "k"])[["kisilan_enerji_kwh", "pv_enerji_kwh"]].sum()
          .assign(oran=lambda d: 100 * d.kisilan_enerji_kwh / d.pv_enerji_kwh).round(2))
    df = ekonomi(kisma)
    print(df[df.senaryo == "temel"].drop(columns="senaryo").round(2).to_string(index=False))
    print(f"Ankara özgül üretim: {pvgis_indir().sum():.0f} kWh/kWp")
