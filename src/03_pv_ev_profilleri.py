"""Aşama 3 – Ankara PV üretim profilleri ve olasılıksal EV şarj modeli.

Çıktılar:
  results/pv_ankara_aylik.png, pv_ankara_temsili_gunler.png, pv_ankara_ozet.csv
  results/ev_dagilimlar.png, ev_toplam_profil.png, ev_ozet.csv
  data/pv/ankara_temsili_gunler_1dk.csv  (sonraki aşamalarda kullanılacak)
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ev_model import EVParametreleri, kontrolsuz_profil, ornekle
from ortak import AGLAR, SONUC, VERI
from pv_profil import gunluk_1dk, pvgis_indir, temsili_gunler

N_KONUT = 55
PV_KWP_KONUT = 4.0       # konut başına örnek PV gücü (yalnızca bu karşılaştırma grafiği için)
N_MONTE_CARLO = 2000
TOHUM = 42


def temel_yuk_toplami() -> np.ndarray:
    """Avrupa AG şebekesindeki 55 konutun toplam 1 dk yük profili [kW]."""
    klasor = AGLAR / "EuropeanLV"
    sekiller = dict(re.findall(r"Loadshape\.(\S+).*?file=(\S+?)\)", (klasor / "LoadShapes.txt").read_text()))
    toplam = np.zeros(1440)
    for satir in (klasor / "Loads.txt").read_text().splitlines():
        m = re.search(r"Yearly=(\S+)", satir)
        if m:
            toplam += np.loadtxt(klasor / sekiller[m.group(1)])
    return toplam


def pv_bolumu():
    saatlik = pvgis_indir("Ankara", 2023)
    yillik = saatlik.sum()
    aylik = saatlik.resample("ME").sum()
    gunler = temsili_gunler(saatlik)
    profiller = pd.DataFrame({ad: gunluk_1dk(saatlik, g) for ad, g in gunler.items()})
    profiller.index.name = "dakika"
    profiller.to_csv(VERI / "pv" / "ankara_temsili_gunler_1dk.csv", float_format="%.5f")

    ozet = pd.Series({"yillik_uretim_kWh_kWp": yillik, "kapasite_faktoru_yuzde": yillik / 8760 * 100,
                      "maks_guc_kW_kWp": saatlik.max(),
                      **{f"gun_{k}": f"{v:%Y-%m-%d} ({profiller[k].sum() / 60:.2f} kWh/kWp)"
                         for k, v in gunler.items()}})
    ozet.to_csv(SONUC / "pv_ankara_ozet.csv", header=False)
    print("--- PV (Ankara, 2023, 1 kWp, 35° güney) ---")
    print(ozet.to_string())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(aylik.index.strftime("%b"), aylik.values, color="#f2a900")
    ax.set_ylabel("Aylık üretim [kWh/kWp]")
    ax.set_title(f"Ankara PV üretimi, 2023 (yıllık {yillik:.0f} kWh/kWp)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "pv_ankara_aylik.png", dpi=200)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    saat = np.arange(1440) / 60
    renk = {"kis": "tab:blue", "ilkbahar": "tab:green", "yaz": "tab:red", "sonbahar": "tab:brown"}
    for ad in profiller:
        mevsim, tur = ad.split("_")
        ax.plot(saat, profiller[ad], color=renk[mevsim], ls="-" if tur == "acik" else "--",
                label=f"{mevsim} – {'açık gün' if tur == 'acik' else 'medyan gün'} ({gunler[ad]:%d.%m})")
    ax.set_xlabel("Yerel saat")
    ax.set_ylabel("Güç [kW/kWp]")
    ax.set_xticks(range(0, 25, 3))
    ax.set_title("Ankara temsili gün PV profilleri (1 dk)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "pv_ankara_temsili_gunler.png", dpi=200)
    return profiller


def ev_bolumu(pv_profiller: pd.DataFrame):
    p = EVParametreleri()
    o = ornekle(N_MONTE_CARLO, p, rng=TOHUM)
    profil = kontrolsuz_profil(o)
    enerji_kontrol = np.abs(profil.sum(1) / 60 - np.minimum(
        o["enerji_sebeke_kwh"], o["guc_kw"] * (24 - o["varis_saat"] + o["ayrilis_saat"]))).max()

    # 55 araçlık filoların toplam profili: N_MONTE_CARLO örneğinden rastgele filolar
    rng = np.random.default_rng(TOHUM)
    filolar = np.array([profil[rng.choice(N_MONTE_CARLO, N_KONUT, replace=False)].sum(0) for _ in range(500)])
    tepe = filolar.max(1)

    ozet = pd.Series({
        "gunluk_mesafe_ort_km": o["mesafe_km"].mean(),
        "gunluk_enerji_ort_kWh": o["enerji_sebeke_kwh"].mean(),
        "sarj_suresi_ort_saat": (profil > 0).sum(1).mean() / 60,
        "enerji_korunum_hatasi_kWh": enerji_kontrol,
        "filo55_tepe_ort_kW": tepe.mean(), "filo55_tepe_p95_kW": np.percentile(tepe, 95),
        "filo55_tepe_saat_ort": f"{int(filolar.argmax(1).mean() // 60):02d}:{int(filolar.argmax(1).mean() % 60):02d}",
        "es_zamanlilik_faktoru": tepe.mean() / (N_KONUT * o["guc_kw"].mean()),
    })
    ozet.to_csv(SONUC / "ev_ozet.csv", header=False)
    print("\n--- EV (kontrolsüz şarj, Monte Carlo) ---")
    print(ozet.to_string())

    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    ax[0, 0].hist(o["varis_saat"], 40, alpha=0.7, label="Varış")
    ax[0, 0].hist(o["ayrilis_saat"], 40, alpha=0.7, label="Ayrılış")
    ax[0, 0].set_xlabel("Saat")
    ax[0, 0].legend()
    ax[0, 1].hist(o["mesafe_km"], 50, color="tab:green")
    ax[0, 1].set_xlabel("Günlük mesafe [km]")
    ax[1, 0].hist(o["enerji_sebeke_kwh"], 50, color="tab:purple")
    ax[1, 0].set_xlabel("Şebekeden çekilen enerji [kWh]")
    ax[1, 1].hist((profil > 0).sum(1) / 60, 50, color="tab:orange")
    ax[1, 1].set_xlabel("Şarj süresi [saat]")
    for a in ax.flat:
        a.set_ylabel("Araç sayısı")
        a.grid(alpha=0.3)
    fig.suptitle(f"EV davranış dağılımları ({N_MONTE_CARLO} örnek)")
    fig.tight_layout()
    fig.savefig(SONUC / "ev_dagilimlar.png", dpi=200)

    saat = np.arange(1440) / 60
    temel = temel_yuk_toplami()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(saat, np.percentile(filolar, 5, 0), np.percentile(filolar, 95, 0), alpha=0.25,
                    color="tab:purple", label="EV filosu (%5–%95)")
    ax.plot(saat, filolar.mean(0), color="tab:purple", label=f"EV filosu ortalaması ({N_KONUT} araç)")
    ax.plot(saat, temel, color="k", lw=1, label="Konut yükü (55 konut)")
    ax.plot(saat, -N_KONUT * PV_KWP_KONUT * pv_profiller["yaz_acik"], color="tab:red",
            label=f"PV, yaz açık gün ({N_KONUT}×{PV_KWP_KONUT:.0f} kWp, negatif)")
    ax.plot(saat, -N_KONUT * PV_KWP_KONUT * pv_profiller["kis_medyan"], color="tab:blue",
            label="PV, kış medyan gün (negatif)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Yerel saat")
    ax.set_ylabel("Güç [kW]")
    ax.set_xticks(range(0, 25, 3))
    ax.set_title("%100 PV ve %100 EV penetrasyonunda zamansal örtüşme")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC / "ev_toplam_profil.png", dpi=200)


if __name__ == "__main__":
    pv = pv_bolumu()
    ev_bolumu(pv)
    print("\nGrafikler results/ klasörüne kaydedildi.")
