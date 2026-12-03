"""Aşama 5 – Olasılıksal barındırma kapasitesi (PV × EV penetrasyon ızgarası).

PV ve EV penetrasyonları %0–100 arasında %10 adımla taranır (11×11 = 121 nokta); her
noktada N_SENARYO Monte Carlo senaryosu (rastgele konut ataması, PV gücü, EV davranışı)
çözülür. Barındırma kapasitesi: herhangi bir ihlal olasılığının ESIK değerini aşmadığı en
yüksek penetrasyon.

Çıktılar (results/):
  hc_ham_sonuclar.csv          tüm senaryolar
  hc_ihlal_olasiligi.csv       nokta başına ihlal olasılıkları
  hc_1b_egriler.png            PV-tek, EV-tek, PV+EV (eşit) eğrileri
  hc_isi_haritasi.png          PV×EV ihlal olasılığı haritaları
  hc_yakinsama.png             Monte Carlo yakınsama
  hc_ozet.csv                  HC değerleri
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hc_motor import Ayarlar, paralel_kos
from ortak import SONUC

N_SENARYO = 300
ESIK = 0.05
ORANLAR = np.round(np.arange(0, 1.01, 0.1), 2)
IHLALLER = {"asiri_gerilim": "Aşırı gerilim", "dusuk_gerilim": "Düşük gerilim",
            "hat_asiri": "Hat aşırı yüklenme", "trafo_asiri": "Trafo aşırı yüklenme"}
ETIKET = ""  # duyarlılık koşuları için dosya adı eki


def kos(ayar: Ayarlar, n_senaryo: int = N_SENARYO, surec: int = 12) -> pd.DataFrame:
    gorevler = [(pv, ev, tohum) for pv in ORANLAR for ev in ORANLAR for tohum in range(n_senaryo)]
    df = pd.DataFrame(paralel_kos(gorevler, ayar, surec))
    df["herhangi"] = df[list(IHLALLER)].any(axis=1)
    return df


def hc(olasilik: pd.Series) -> float:
    """İhlal olasılığının ESIK'i aşmadığı en yüksek penetrasyon (monoton olmayan durumda ilk aşımdan önceki)."""
    asim = olasilik[olasilik > ESIK]
    if asim.empty:
        return olasilik.index.max()
    onceki = olasilik.index[olasilik.index < asim.index.min()]
    return onceki.max() if len(onceki) else 0.0


def hc_enterpole(olasilik: pd.Series) -> float:
    """ESIK'in ilk aşıldığı aralıkta doğrusal enterpolasyonla sürekli HC tahmini."""
    x, y = olasilik.index.values, olasilik.values
    for i in range(1, len(x)):
        if y[i] > ESIK >= y[i - 1]:
            return x[i - 1] + (ESIK - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    return x[-1] if y[-1] <= ESIK else 0.0


def wilson(p: np.ndarray, n: np.ndarray, z: float = 1.96):
    m = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return m - h, m + h


def grafikler(df: pd.DataFrame, ek: str = "") -> pd.Series:
    olas = df.groupby(["pv_oran", "ev_oran"])[list(IHLALLER) + ["herhangi"]].mean()
    olas.to_csv(SONUC / f"hc_ihlal_olasiligi{ek}.csv", float_format="%.4f")

    pv_tek = olas.xs(0.0, level="ev_oran")
    ev_tek = olas.xs(0.0, level="pv_oran")
    esit = olas[olas.index.get_level_values(0) == olas.index.get_level_values(1)].droplevel(1)
    ozet = pd.Series({"HC_PV_tek_yuzde": hc(pv_tek.herhangi) * 100,
                      "HC_EV_tek_yuzde": hc(ev_tek.herhangi) * 100,
                      "HC_PV+EV_esit_yuzde": hc(esit.herhangi) * 100,
                      "HC_PV_tek_enterpole_yuzde": hc_enterpole(pv_tek.herhangi) * 100,
                      "HC_EV_tek_enterpole_yuzde": hc_enterpole(ev_tek.herhangi) * 100,
                      "HC_PV+EV_esit_enterpole_yuzde": hc_enterpole(esit.herhangi) * 100})
    # PV penetrasyonuna göre izin verilen en yüksek EV penetrasyonu (sınır eğrisi)
    sinir = {pv: hc(olas.xs(pv, level="pv_oran").herhangi) for pv in ORANLAR}
    for pv, ev in sinir.items():
        ozet[f"EV_sinir_PV{int(pv * 100)}"] = ev * 100
    ozet.to_csv(SONUC / f"hc_ozet{ek}.csv", header=False)

    # 1B eğriler
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for a, (baslik, veri) in zip(ax, [("Yalnızca PV", pv_tek), ("Yalnızca EV", ev_tek),
                                     ("PV + EV (eşit penetrasyon)", esit)]):
        for k, ad in IHLALLER.items():
            a.plot(veri.index * 100, veri[k] * 100, marker=".", label=ad)
        a.plot(veri.index * 100, veri.herhangi * 100, "k-", lw=2, label="Herhangi bir ihlal")
        a.axhline(ESIK * 100, color="r", ls="--", lw=1)
        h = hc(veri.herhangi) * 100
        a.axvline(h, color="gray", ls=":")
        a.set_title(f"{baslik} – HC = %{h:.0f}")
        a.set_xlabel("Penetrasyon [%]")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("İhlal olasılığı [%]")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SONUC / f"hc_1b_egriler{ek}.png", dpi=200)

    # Isı haritaları
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a, k, baslik in zip(ax, ["herhangi", "asiri_gerilim", "hat_asiri"],
                            ["Herhangi bir ihlal", "Aşırı gerilim", "Hat aşırı yüklenme"]):
        m = olas[k].unstack("ev_oran").values * 100  # satır: PV, sütun: EV
        im = a.imshow(m, origin="lower", cmap="RdYlGn_r", vmin=0, vmax=100,
                      extent=[-5, 105, -5, 105], aspect="auto")
        a.contour(ORANLAR * 100, ORANLAR * 100, m, levels=[ESIK * 100], colors="k", linewidths=2)
        a.set_xlabel("EV penetrasyonu [%]")
        a.set_ylabel("PV penetrasyonu [%]")
        a.set_title(f"{baslik} olasılığı [%]")
        fig.colorbar(im, ax=a)
    fig.suptitle(f"PV × EV ihlal olasılığı (siyah çizgi: %{ESIK * 100:.0f} eşiği)")
    fig.tight_layout()
    fig.savefig(SONUC / f"hc_isi_haritasi{ek}.png", dpi=200)
    return ozet


def yakinsama(df: pd.DataFrame, ek: str = "") -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for pv, ev in [(0.3, 0.0), (0.0, 0.3), (0.3, 0.3), (0.5, 0.5)]:
        s = df[(df.pv_oran == pv) & (df.ev_oran == ev)].sort_values("tohum").herhangi
        n = np.arange(1, len(s) + 1)
        p = s.cumsum().values / n
        ax.plot(n, p * 100, label=f"PV %{pv * 100:.0f}, EV %{ev * 100:.0f}")
        alt, ust = wilson(p, n)
        ax.fill_between(n, alt * 100, ust * 100, alpha=0.15)
    ax.set_xlabel("Senaryo sayısı")
    ax.axhline(ESIK * 100, color="r", ls="--", lw=1)
    ax.set_ylabel("İhlal olasılığı tahmini [%] (%95 Wilson GA)")
    ax.set_title("Monte Carlo yakınsaması")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / f"hc_yakinsama{ek}.png", dpi=200)


if __name__ == "__main__":
    ham = SONUC / f"hc_ham_sonuclar{ETIKET}.csv"
    if "--grafik" in sys.argv:          # simülasyonu atla, kayıtlı sonuçlardan çiz
        df = pd.read_csv(ham)
    else:
        df = kos(Ayarlar())
        df.to_csv(ham, index=False, float_format="%.5f")
    ozet = grafikler(df, ETIKET)
    yakinsama(df, ETIKET)
    print(ozet.to_string())
