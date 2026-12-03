"""Aşama 2 – IEEE 13 baralı test şebekesinde OpenDSS modelinin doğrulanması.

OpenDSS düğüm gerilimleri, IEEE PES Dağıtım Sistemi Analiz Alt Komitesi'nin yayımladığı
referans güç akışı sonuçlarıyla (Kersting, IEEE 13 Node Test Feeder) karşılaştırılır.
İki durum çözülür:
  (a) regülatör kontrolü serbest (OpenDSS kendi kademesini seçer)
  (b) kademeler referanstaki değerlere sabit (10, 8, 11 → 1.0625, 1.0500, 1.06875)
"""
import matplotlib.pyplot as plt
import numpy as np
import opendssdirect as dss
import pandas as pd

from ortak import IEEE13_DSS, SONUC, dss_yukle

# Yayımlanmış referans gerilim genlikleri [pu] (faz A, B, C)
REFERANS = {
    "650": (1.0000, 1.0000, 1.0000),
    "rg60": (1.0625, 1.0500, 1.0687),
    "632": (1.0210, 1.0420, 1.0174),
    "633": (1.0180, 1.0401, 1.0148),
    "634": (0.9940, 1.0218, 0.9960),
    "645": (None, 1.0329, 1.0155),
    "646": (None, 1.0311, 1.0134),
    "652": (0.9825, None, None),
    "671": (0.9900, 1.0529, 0.9778),
    "675": (0.9835, 1.0553, 0.9758),
    "680": (0.9900, 1.0529, 0.9778),
    "684": (0.9881, None, 0.9758),
    "611": (None, None, 0.9738),
    "692": (0.9900, 1.0529, 0.9777),
}


def coz(sabit_kademe: bool) -> tuple[dict, list]:
    dss_yukle(dss, IEEE13_DSS)
    if sabit_kademe:
        for reg, tap in (("Reg1", 1.0625), ("Reg2", 1.0500), ("Reg3", 1.06875)):
            dss.Text.Command(f"Transformer.{reg}.Taps=[1.0 {tap}]")
        dss.Text.Command("Set ControlMode=OFF")
    dss.Solution.Solve()
    gerilim = dict(zip([n.lower() for n in dss.Circuit.AllNodeNames()], dss.Circuit.AllBusMagPu()))
    kademeler = []
    for reg in ("Reg1", "Reg2", "Reg3"):
        dss.Transformers.Name(reg)
        dss.Transformers.Wdg(2)
        kademeler.append(round((dss.Transformers.Tap() - 1) / 0.00625))
    return gerilim, kademeler


def karsilastir(gerilim: dict) -> pd.DataFrame:
    satirlar = []
    for bara, degerler in REFERANS.items():
        for faz, ref in zip("ABC", degerler):
            if ref is None:
                continue
            v = gerilim[f"{bara}.{'ABC'.index(faz) + 1}"]
            satirlar.append({"dugum": f"{bara}.{faz}", "referans_pu": ref, "opendss_pu": v,
                             "bagil_hata_yuzde": abs(v - ref) / ref * 100})
    return pd.DataFrame(satirlar)


if __name__ == "__main__":
    sonuclar = {}
    for ad, sabit in (("serbest", False), ("sabit_kademe", True)):
        gerilim, kademe = coz(sabit)
        df = karsilastir(gerilim)
        df.to_csv(SONUC / f"ieee13_karsilastirma_{ad}.csv", index=False, float_format="%.5f")
        sonuclar[ad] = df
        print(f"[{ad}] kademeler={kademe}  düğüm={len(df)}  "
              f"ortalama hata=%{df.bagil_hata_yuzde.mean():.3f}  maks=%{df.bagil_hata_yuzde.max():.3f}")

    df = sonuclar["sabit_kademe"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    x = np.arange(len(df))
    ax1.plot(x, df.referans_pu, "ko", label="IEEE referans")
    ax1.plot(x, df.opendss_pu, "rx", label="OpenDSS (sabit kademe)")
    ax1.plot(x, sonuclar["serbest"].opendss_pu, "b+", label="OpenDSS (serbest kademe)")
    ax1.set_ylabel("Gerilim [pu]")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.bar(x - 0.2, sonuclar["serbest"].bagil_hata_yuzde, 0.4, label="Serbest kademe")
    ax2.bar(x + 0.2, df.bagil_hata_yuzde, 0.4, label="Sabit kademe")
    ax2.set_ylabel("Bağıl hata [%]")
    ax2.set_xticks(x, df.dugum, rotation=90)
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.suptitle("IEEE 13 baralı şebeke – OpenDSS doğrulaması")
    fig.tight_layout()
    fig.savefig(SONUC / "ieee13_karsilastirma.png", dpi=200)
    print("Kaydedildi:", SONUC / "ieee13_karsilastirma.png")
