"""Ek analiz 1 – Gerilim dengesizliği (VUF) ölçütünün barındırma kapasitesine etkisi.

Aşama 6'daki dokuz strateji, aynı tohumlar ve aynı ızgarayla yeniden çözülür; motor artık her
adımda üç fazlı AG baralarındaki en büyük VUF = |V2|/|V1| değerini de kaydeder.
Ortak rastgele sayılar nedeniyle diğer ihlal bayrakları Aşama 6 ile birebir aynıdır (kontrol
edilir); HC farkı yalnızca VUF > %2 (EN 50160) ölçütünün eklenmesinden kaynaklanır.

Çıktılar: results/dengesizlik/ham_<kod>.csv, results/dengesizlik_ozet.csv,
          results/dengesizlik_vuf.png
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ortak import SONUC

a6 = importlib.import_module("06_azaltim_stratejileri")
a6.KLASOR = SONUC / "dengesizlik"
IHLALLER_VUF = a6.IHLALLER + ["dengesizlik"]
N_BOOTSTRAP = 1000


def hc_ve_ga(d: pd.DataFrame, bayrak: pd.Series, rng) -> tuple:
    m = d.assign(b=bayrak).pivot(index="tohum", columns="k", values="b").astype(float)
    x = m.columns.values / a6.N_KONUT * 100
    hc = a6.hc_enterpole(x, m.mean().values)
    boot = [a6.hc_enterpole(x, m.values[rng.integers(0, len(m), len(m))].mean(0)) for _ in range(N_BOOTSTRAP)]
    return hc, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main():
    a6.KLASOR.mkdir(exist_ok=True)
    veriler = {kod: a6.kos(kod, ayar) for kod, (_, ayar) in a6.STRATEJILER.items()}
    rng = np.random.default_rng(0)
    satirlar = []
    for kod, df in veriler.items():
        eski = pd.read_csv(SONUC / "azaltim" / f"ham_{kod}.csv")
        ayni = (eski[a6.IHLALLER].values == df[a6.IHLALLER].values).mean()
        for durum in a6.DURUMLAR:
            d = df[df.durum == durum]
            hc0, a0, u0 = hc_ve_ga(d, d[a6.IHLALLER].any(axis=1), rng)
            hc1, a1, u1 = hc_ve_ga(d, d[IHLALLER_VUF].any(axis=1), rng)
            k_hc = min(a6.K_LISTE, key=lambda k: abs(k / a6.N_KONUT * 100 - hc1))
            satirlar.append(dict(
                strateji=kod, durum=durum, HC_VUFsuz=hc0, HC_VUFlu=hc1, GA95_alt=a1, GA95_ust=u1,
                VUF_maks_HCde_ort=d[d.k == k_hc].vuf_maks.mean(),
                VUF_maks_HCde_p95=d[d.k == k_hc].vuf_maks.quantile(0.95),
                VUF_maks_tum=d.vuf_maks.max(),
                P_dengesizlik_maks=d.groupby("k").dengesizlik.mean().max(),
                asama6_bayrak_uyumu=ayni))
    ozet = pd.DataFrame(satirlar)
    ozet.to_csv(SONUC / "dengesizlik_ozet.csv", index=False, float_format="%.3f")
    print(ozet.to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for a, durum in zip(ax, a6.DURUMLAR):
        for kod in ("S0", "S1", "S3", "S4", "S6"):
            d = veriler[kod][veriler[kod].durum == durum].groupby("k").vuf_maks
            a.plot(d.mean().index / a6.N_KONUT * 100, d.quantile(0.95), marker=".", label=kod)
        a.axhline(2.0, color="r", ls="--", lw=1)
        a.set_title(durum)
        a.set_xlabel("Penetrasyon [%]")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("En büyük VUF, %95 yüzdelik [%]")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(SONUC / "dengesizlik_vuf.png", dpi=200)


if __name__ == "__main__":
    main()
