"""Aşama 5b – Eşik çevresinde ince çözünürlüklü barındırma kapasitesi.

Penetrasyon konut sayısı olarak taranır (k/55, k = K_MIN..K_MAX; 1 konut ≈ %1,8).
Üç durum: yalnızca PV, yalnızca EV, PV+EV eşit. Her noktada N_SENARYO senaryo.
HC, %5 eşiğinin ilk aşıldığı aralıkta doğrusal enterpolasyonla bulunur; belirsizliği
tohumlar üzerinden bootstrap ile %95 güven aralığı olarak verilir.

Çıktılar (results/): hc_ince_ham.csv, hc_ince_olasilik.csv, hc_ince_ozet.csv, hc_ince_egriler.png
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hc_motor import Ayarlar, paralel_kos
from ortak import SONUC

N_KONUT = 55
K_MIN, K_MAX = 5, 30
N_SENARYO = 1000
N_BOOTSTRAP = 1000
ESIK = 0.05
IHLALLER = ["asiri_gerilim", "dusuk_gerilim", "hat_asiri", "trafo_asiri"]
DURUMLAR = {"PV": (1, 0), "EV": (0, 1), "PV+EV": (1, 1)}


def kos(surec: int = 12) -> pd.DataFrame:
    gorevler, etiket = [], []
    for ad, (a, b) in DURUMLAR.items():
        for k in range(K_MIN, K_MAX + 1):
            for tohum in range(N_SENARYO):
                gorevler.append((a * k / N_KONUT, b * k / N_KONUT, tohum))
                etiket.append((ad, k))
    df = pd.DataFrame(paralel_kos(gorevler, Ayarlar(), surec, chunksize=100))
    df["durum"] = [e[0] for e in etiket]
    df["k"] = [e[1] for e in etiket]
    df["herhangi"] = df[IHLALLER].any(axis=1)
    return df


def hc_enterpole(x: np.ndarray, y: np.ndarray) -> float:
    for i in range(1, len(x)):
        if y[i] > ESIK >= y[i - 1]:
            return x[i - 1] + (ESIK - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    return np.nan if y[0] > ESIK else x[-1]


def analiz(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    olas = df.groupby(["durum", "k"])[IHLALLER + ["herhangi"]].mean()
    olas.to_csv(SONUC / "hc_ince_olasilik.csv", float_format="%.4f")
    satirlar = []
    for ad in DURUMLAR:
        d = df[df.durum == ad]
        # tohum × k ihlal matrisi
        m = d.pivot(index="tohum", columns="k", values="herhangi").astype(float)
        x = m.columns.values / N_KONUT * 100
        hc = hc_enterpole(x, m.mean().values)
        boot = np.array([hc_enterpole(x, m.values[rng.integers(0, len(m), len(m))].mean(0))
                         for _ in range(N_BOOTSTRAP)])
        # HC noktasındaki baskın ihlal türü
        k_sonra = int(np.ceil(hc / 100 * N_KONUT))
        baskin = olas.loc[(ad, min(k_sonra, K_MAX)), IHLALLER].idxmax()
        satirlar.append({"durum": ad, "HC_yuzde": hc,
                         "GA95_alt": np.nanpercentile(boot, 2.5), "GA95_ust": np.nanpercentile(boot, 97.5),
                         "HC_konut": hc / 100 * N_KONUT, "baskin_ihlal": baskin})
    ozet = pd.DataFrame(satirlar).set_index("durum")
    ozet.to_csv(SONUC / "hc_ince_ozet.csv", float_format="%.2f")
    return olas, ozet


def grafik(olas: pd.DataFrame, ozet: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    renk = {"PV": "tab:orange", "EV": "tab:purple", "PV+EV": "k"}
    for ad in DURUMLAR:
        o = olas.loc[ad]
        x = o.index.values / N_KONUT * 100
        p = o.herhangi.values
        n = N_SENARYO
        z = 1.96
        merkez = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        yari = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        ax.plot(x, p * 100, marker=".", color=renk[ad],
                label=f"{ad}: HC = %{ozet.loc[ad, 'HC_yuzde']:.1f} "
                      f"[{ozet.loc[ad, 'GA95_alt']:.1f}–{ozet.loc[ad, 'GA95_ust']:.1f}]")
        ax.fill_between(x, (merkez - yari) * 100, (merkez + yari) * 100, color=renk[ad], alpha=0.15)
        ax.axvspan(ozet.loc[ad, "GA95_alt"], ozet.loc[ad, "GA95_ust"], color=renk[ad], alpha=0.08)
    ax.axhline(ESIK * 100, color="r", ls="--", lw=1)
    ax.set_xlabel("Penetrasyon [%] (1 konut ≈ %1,8)")
    ax.set_ylabel("Herhangi bir ihlal olasılığı [%]")
    ax.set_ylim(0, 40)
    ax.set_title(f"İnce çözünürlüklü barındırma kapasitesi ({N_SENARYO} senaryo/nokta, %95 GA)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "hc_ince_egriler.png", dpi=200)


if __name__ == "__main__":
    ham = SONUC / "hc_ince_ham.csv"
    if "--grafik" in sys.argv:
        df = pd.read_csv(ham)
    else:
        df = kos()
        df.to_csv(ham, index=False, float_format="%.5f")
    olas, ozet = analiz(df)
    grafik(olas, ozet)
    print(ozet.to_string())
