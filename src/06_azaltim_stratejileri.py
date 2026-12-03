"""Aşama 6 – Azaltım stratejilerinin barındırma kapasitesine etkisi.

Her strateji için üç durum (yalnızca PV, yalnızca EV, PV+EV eşit) penetrasyon k/55 ile
(k = K_LISTE) taranır; her noktada N_SENARYO senaryo. Tüm stratejiler aynı tohumları kullanır.
HC: %5 ihlal eşiğinin enterpolasyonu; %95 GA: tohumlar üzerinden bootstrap.

Strateji başına ham sonuç ayrı dosyaya yazılır (results/azaltim/ham_<kod>.csv); dosya varsa
o strateji atlanır – koşu yarıda kalırsa kaldığı yerden devam eder.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hc_motor import Ayarlar, paralel_kos
from ortak import SONUC

N_KONUT = 55
K_LISTE = list(range(4, 55, 2))           # %7,3 … %98,2, ~%3,6 adım
N_SENARYO = 300
N_BOOTSTRAP = 1000
ESIK = 0.05
IHLALLER = ["asiri_gerilim", "dusuk_gerilim", "hat_asiri", "trafo_asiri"]
DURUMLAR = {"PV": (1, 0), "EV": (0, 1), "PV+EV": (1, 1)}
KLASOR = SONUC / "azaltim"

STRATEJILER = {
    "S0": ("Temel", Ayarlar()),
    "S1": ("Akıllı (yayılmış) şarj", Ayarlar(sarj="yayilmis")),
    "S2": ("Volt-VAR", Ayarlar(pv_kontrol="voltvar")),
    "S3": ("Volt-VAR + Volt-Watt", Ayarlar(pv_kontrol="voltvar_voltwatt")),
    "S4": ("Kaynak 1,02 pu", Ayarlar(kaynak_pu=1.02)),
    "S5": ("Batarya\nöz tüketim", Ayarlar(batarya_kwh=10.0, batarya_kw=5.0)),
    "S5b": ("Batarya\ntahminli tepe", Ayarlar(batarya_kwh=10.0, batarya_kw=5.0, batarya_mod="tepe_tahminli")),
    "S5c": ("Batarya\n%50 ihracat", Ayarlar(batarya_kwh=10.0, batarya_kw=5.0, batarya_mod="ihracat_siniri",
                                           batarya_ihracat_orani=0.5)),
    "S6": ("Kombine (S1+S3+S4)", Ayarlar(sarj="yayilmis", pv_kontrol="voltvar_voltwatt", kaynak_pu=1.02)),
}


def kos(kod: str, ayar: Ayarlar) -> pd.DataFrame:
    dosya = KLASOR / f"ham_{kod}.csv"
    if dosya.exists():
        return pd.read_csv(dosya)
    gorevler, etiket = [], []
    for ad, (a, b) in DURUMLAR.items():
        for k in K_LISTE:
            for tohum in range(N_SENARYO):
                gorevler.append((a * k / N_KONUT, b * k / N_KONUT, tohum))
                etiket.append((ad, k))
    print(f"[{kod}] {STRATEJILER[kod][0]}", flush=True)
    df = pd.DataFrame(paralel_kos(gorevler, ayar, chunksize=25))
    df["durum"] = [e[0] for e in etiket]
    df["k"] = [e[1] for e in etiket]
    df["herhangi"] = df[IHLALLER].any(axis=1)
    df.to_csv(dosya, index=False, float_format="%.5f")
    return df


def hc_enterpole(x: np.ndarray, y: np.ndarray) -> float:
    for i in range(1, len(x)):
        if y[i] > ESIK >= y[i - 1]:
            return x[i - 1] + (ESIK - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    if y[0] > ESIK:
        return x[0]                      # taranan aralığın altında
    return 100.0                         # tüm aralıkta eşik aşılmadı


def analiz(veriler: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    satirlar = []
    for kod, df in veriler.items():
        for ad in DURUMLAR:
            d = df[df.durum == ad]
            m = d.pivot(index="tohum", columns="k", values="herhangi").astype(float)
            x = m.columns.values / N_KONUT * 100
            hc = hc_enterpole(x, m.mean().values)
            boot = [hc_enterpole(x, m.values[rng.integers(0, len(m), len(m))].mean(0)) for _ in range(N_BOOTSTRAP)]
            olas = d.groupby("k")[IHLALLER].mean()
            k_hc = min(K_LISTE, key=lambda k: abs(k / N_KONUT * 100 - hc))
            dk = d[d.k == k_hc]
            # HC'nin hemen üstündeki noktada en olası ihlal (hiç ihlal yoksa "yok")
            p_ust = olas.loc[min(k for k in K_LISTE if k / N_KONUT * 100 >= hc) if hc < 100 else K_LISTE[-1]]
            satirlar.append({
                "strateji": kod, "ad": STRATEJILER[kod][0], "durum": ad, "HC_yuzde": hc,
                "GA95_alt": np.percentile(boot, 2.5), "GA95_ust": np.percentile(boot, 97.5),
                "baskin_ihlal": p_ust.idxmax() if p_ust.max() > 0 else "yok",
                "baskin_ihlal_olasilik": p_ust.max(),
                "kisilan_enerji_yuzde_HC": 100 * dk.kisilan_enerji_kwh.sum() / max(dk.pv_enerji_kwh.sum(), 1e-9),
                "yakinsamayan_adim": int(d.yakinsamayan_adim.sum()),
            })
    ozet = pd.DataFrame(satirlar)
    ozet.to_csv(SONUC / "azaltim_ozet.csv", index=False, float_format="%.2f")
    return ozet


def grafikler(veriler: dict, ozet: pd.DataFrame) -> None:
    # HC çubuk grafiği
    fig, ax = plt.subplots(figsize=(12, 5))
    gen = 0.26
    renk = {"PV": "tab:orange", "EV": "tab:purple", "PV+EV": "dimgray"}
    kodlar = list(STRATEJILER)
    for j, durum in enumerate(DURUMLAR):
        o = ozet[ozet.durum == durum].set_index("strateji").loc[kodlar]
        x = np.arange(len(kodlar)) + (j - 1) * gen
        ax.bar(x, o.HC_yuzde, gen, color=renk[durum], label=durum,
               yerr=[o.HC_yuzde - o.GA95_alt, o.GA95_ust - o.HC_yuzde], capsize=3)
        for xi, h in zip(x, o.HC_yuzde):
            ax.text(xi, h + 2, f"{h:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(kodlar)), [f"{k}\n{STRATEJILER[k][0]}" for k in kodlar], fontsize=8)
    ax.set_ylabel("Barındırma kapasitesi [%] (%95 GA)")
    ax.set_ylim(0, 110)
    ax.set_title("Azaltım stratejilerinin barındırma kapasitesine etkisi")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "azaltim_hc_cubuk.png", dpi=200)

    # İhlal olasılığı eğrileri
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for a, durum in zip(ax, DURUMLAR):
        for kod, df in veriler.items():
            p = df[df.durum == durum].groupby("k").herhangi.mean()
            a.plot(p.index / N_KONUT * 100, p * 100, marker=".", label=f"{kod} {STRATEJILER[kod][0]}")
        a.axhline(ESIK * 100, color="r", ls="--", lw=1)
        a.set_title(durum)
        a.set_xlabel("Penetrasyon [%]")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Herhangi bir ihlal olasılığı [%]")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SONUC / "azaltim_egriler.png", dpi=200)

    # Volt-Watt kısma maliyeti
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for kod in ("S3", "S6"):
        if kod in veriler:
            d = veriler[kod][veriler[kod].durum == "PV"].groupby("k")[["kisilan_enerji_kwh", "pv_enerji_kwh"]].sum()
            ax.plot(d.index / N_KONUT * 100, 100 * d.kisilan_enerji_kwh / d.pv_enerji_kwh, marker=".",
                    label=f"{kod} {STRATEJILER[kod][0]}")
    ax.set_xlabel("PV penetrasyonu [%]")
    ax.set_ylabel("Kısılan PV enerjisi [%]")
    ax.set_title("Volt-Watt kaynaklı PV kısma (ilkbahar açık gün)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "azaltim_kisma.png", dpi=200)


if __name__ == "__main__":
    KLASOR.mkdir(exist_ok=True)
    secili = [a for a in sys.argv[1:] if a in STRATEJILER] or list(STRATEJILER)
    veriler = {kod: kos(kod, STRATEJILER[kod][1]) for kod in secili}
    ozet = analiz(veriler)
    grafikler(veriler, ozet)
    print(ozet.drop(columns="ad").to_string(index=False))
