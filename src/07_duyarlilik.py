"""Aşama 7 – Duyarlılık analizi.

Deneyler (her biri bir parametreyi temel duruma göre değiştirir; N_SENARYO senaryo/nokta):
  gun       : 8 temsili gün (4 mevsim × açık/medyan) – S0, durum PV ve PV+EV
  gun_str   : S5b, S5c, S6 stratejileri 3 ek günde – stratejiler başka günlerde de işe yarıyor mu?
  kaynak    : kaynak gerilimi 1,00 / 1,03 / 1,04 / 1,06 pu (1,02 ve 1,05 Aşama 6'dan)
  trafo     : 250 kVA trafo (lisanssız %50 sınırı = 125 kW PV)
  ev        : şarj gücü (hepsi 3,7 / hepsi 7,4 kW), günlük mesafe medyanı (24 / 40 km),
              eve varış ortalaması (17 / 19)
  olcut     : ihlal ölçütü (aşırı gerilim 1,06 / 1,08 / 1,10 pu; hat sınırı %100 / %120) –
              yeniden simülasyon gerekmez, Aşama 6 S0 ham verisinden hesaplanır.

Ham sonuçlar results/duyarlilik/ham_<ad>.csv; dosya varsa koşu atlanır (kaldığı yerden devam).
Not: temel konut yük profili tüm günlerde aynıdır (şebekenin tek günlük profili) – sınırlama.
"""
import importlib
import sys
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ev_model import EVParametreleri
from hc_motor import Ayarlar, paralel_kos
from ortak import SONUC

a6 = importlib.import_module("06_azaltim_stratejileri")
hc_enterpole, K_LISTE, N_KONUT, IHLALLER = a6.hc_enterpole, a6.K_LISTE, a6.N_KONUT, a6.IHLALLER

N_SENARYO = 200
N_BOOTSTRAP = 500
KLASOR = SONUC / "duyarlilik"
DURUM = {"PV": (1, 0), "EV": (0, 1), "PV+EV": (1, 1)}
GUNLER = ["kis_acik", "kis_medyan", "ilkbahar_acik", "ilkbahar_medyan",
          "yaz_acik", "yaz_medyan", "sonbahar_acik", "sonbahar_medyan"]
EK_GUNLER = ["yaz_acik", "ilkbahar_medyan", "kis_acik"]
STR = {k: a6.STRATEJILER[k][1] for k in ("S0", "S5b", "S5c", "S6")}
EVP = EVParametreleri()

# (deney, değer etiketi, strateji, ayar, ev_param, durumlar)
DENEYLER = []
for g in GUNLER:
    DENEYLER.append(("gun", g, "S0", replace(STR["S0"], gun=g), EVP, ["PV", "PV+EV"]))
for g in EK_GUNLER:
    for s in ("S5b", "S5c", "S6"):
        DENEYLER.append(("gun_str", g, s, replace(STR[s], gun=g), EVP, ["PV", "PV+EV"]))
for u in (1.00, 1.03, 1.04, 1.06):
    DENEYLER.append(("kaynak", f"{u:.2f}", "S0", Ayarlar(kaynak_pu=u), EVP, list(DURUM)))
DENEYLER.append(("trafo", "250", "S0", Ayarlar(trafo_kva=250.0), EVP, list(DURUM)))
for etiket, p in [("sarj_3.7", replace(EVP, sarj_gucu_kw=(3.7,), sarj_gucu_olasilik=(1.0,))),
                  ("sarj_7.4", replace(EVP, sarj_gucu_kw=(7.4,), sarj_gucu_olasilik=(1.0,))),
                  ("mesafe_24", replace(EVP, mesafe_medyan_km=24.0)),
                  ("mesafe_40", replace(EVP, mesafe_medyan_km=40.0)),
                  ("varis_17", replace(EVP, varis_ort_saat=17.0)),
                  ("varis_19", replace(EVP, varis_ort_saat=19.0))]:
    DENEYLER.append(("ev", etiket, "S0", Ayarlar(), p, ["EV"]))


def kos(deney, deger, strateji, ayar, ev_param, durumlar) -> pd.DataFrame:
    dosya = KLASOR / f"ham_{deney}_{deger}_{strateji}.csv"
    if dosya.exists():
        return pd.read_csv(dosya)
    gorevler, etiket = [], []
    for ad in durumlar:
        a, b = DURUM[ad]
        for k in K_LISTE:
            for tohum in range(N_SENARYO):
                gorevler.append((a * k / N_KONUT, b * k / N_KONUT, tohum, ev_param))
                etiket.append((ad, k))
    print(f"[{deney} / {deger} / {strateji}]", flush=True)
    df = pd.DataFrame(paralel_kos(gorevler, ayar, chunksize=25))
    df["durum"] = [e[0] for e in etiket]
    df["k"] = [e[1] for e in etiket]
    df["herhangi"] = df[IHLALLER].any(axis=1)
    df.to_csv(dosya, index=False, float_format="%.5f")
    return df


def hc_ga(d: pd.DataFrame, kolon: str = "herhangi", rng=None) -> tuple[float, float, float, str]:
    """HC, %95 bootstrap GA ve HC'nin üstündeki ilk noktada baskın ihlal."""
    rng = rng or np.random.default_rng(0)
    m = d.pivot(index="tohum", columns="k", values=kolon).astype(float)
    x = m.columns.values / N_KONUT * 100
    hc = hc_enterpole(x, m.mean().values)
    boot = [hc_enterpole(x, m.values[rng.integers(0, len(m), len(m))].mean(0)) for _ in range(N_BOOTSTRAP)]
    ust = [k for k in m.columns if k / N_KONUT * 100 >= hc]
    olas = d[d.k == (ust[0] if ust else m.columns[-1])][IHLALLER].mean()
    return hc, np.percentile(boot, 2.5), np.percentile(boot, 97.5), (olas.idxmax() if olas.max() > 0 else "yok")


def olcut_analizi() -> pd.DataFrame:
    """İhlal ölçütüne duyarlılık – Aşama 6 S0 ham verisi (300 senaryo) üzerinden."""
    d = pd.read_csv(SONUC / "azaltim" / "ham_S0.csv")
    satir = []
    for v_ust in (1.06, 1.08, 1.10):
        for hat_sinir in (100, 120):
            d["herhangi"] = ((d.vmax > v_ust) | (d.vmin < 0.90) | (d.hat_maks > hat_sinir) | (d.trafo_maks > 100))
            for ad in DURUM:
                hc, lo, hi, _ = hc_ga(d[d.durum == ad])
                satir.append(dict(deney="olcut", deger=f"V<={v_ust:.2f}, hat<={hat_sinir}%", strateji="S0",
                                  durum=ad, HC_yuzde=hc, GA95_alt=lo, GA95_ust=hi, baskin_ihlal="-"))
    return pd.DataFrame(satir)


def grafikler(oz: pd.DataFrame) -> None:
    renk = {"PV": "tab:orange", "EV": "tab:purple", "PV+EV": "dimgray"}

    def cubuk(ax, o, baslik, etiketler=None):
        durumlar = [d for d in DURUM if d in set(o.durum)]
        degerler = list(dict.fromkeys(o.deger))
        gen = 0.8 / len(durumlar)
        for j, du in enumerate(durumlar):
            oo = o[o.durum == du].set_index("deger").reindex(degerler)
            x = np.arange(len(degerler)) + (j - (len(durumlar) - 1) / 2) * gen
            ax.bar(x, oo.HC_yuzde, gen, color=renk[du], label=du,
                   yerr=[oo.HC_yuzde - oo.GA95_alt, oo.GA95_ust - oo.HC_yuzde], capsize=2)
            for xi, h in zip(x, oo.HC_yuzde):
                if np.isfinite(h):
                    ax.text(xi, h + 1.5, f"{h:.0f}", ha="center", fontsize=6)
        ax.set_xticks(range(len(degerler)), etiketler or degerler, fontsize=7, rotation=20)
        ax.set_ylim(0, 110)
        ax.set_title(baslik, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7)

    fig, ax = plt.subplots(3, 2, figsize=(14, 13))
    ax = ax.ravel()
    cubuk(ax[0], oz[oz.deney == "gun"], "(a) Temsili gün – S0")
    o = oz[oz.deney == "gun_str"].copy()
    o["deger"] = o.strateji + "\n" + o.deger
    cubuk(ax[1], o.sort_values(["strateji"], kind="stable"), "(b) Stratejiler farklı günlerde")
    o = oz[oz.deney.isin(["kaynak", "kaynak_a6"])].copy().sort_values("deger")
    cubuk(ax[2], o, "(c) Kaynak gerilimi [pu] – S0")
    cubuk(ax[3], oz[oz.deney.isin(["trafo", "trafo_a6"])].sort_values("deger", ascending=False),
          "(d) Trafo gücü [kVA] – S0")
    cubuk(ax[4], oz[oz.deney.isin(["ev", "ev_a6"])], "(e) EV parametreleri – EV-tek")
    cubuk(ax[5], oz[oz.deney == "olcut"], "(f) İhlal ölçütü – S0")
    for a in ax[::2]:
        a.set_ylabel("Barındırma kapasitesi [%] (%95 GA)")
    fig.tight_layout()
    fig.savefig(SONUC / "duyarlilik.png", dpi=200)


if __name__ == "__main__":
    KLASOR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    satir = []
    for deney, deger, strateji, ayar, p, durumlar in DENEYLER:
        if len(sys.argv) > 1 and deney not in sys.argv[1:]:
            continue
        df = kos(deney, deger, strateji, ayar, p, durumlar)
        for ad in durumlar:
            hc, lo, hi, baskin = hc_ga(df[df.durum == ad], rng=rng)
            satir.append(dict(deney=deney, deger=deger, strateji=strateji, durum=ad,
                              HC_yuzde=hc, GA95_alt=lo, GA95_ust=hi, baskin_ihlal=baskin))
    # Aşama 6'daki temel değerleri (ilkbahar açık, 1,05 pu, 800 kVA, temel EV) referans olarak ekle
    a6oz = pd.read_csv(SONUC / "azaltim_ozet.csv")
    ref = a6oz[a6oz.strateji == "S0"]
    for deney, deger, durumlar in [("kaynak_a6", "1.05", list(DURUM)), ("trafo_a6", "800", list(DURUM)),
                                   ("ev_a6", "temel", ["EV"])]:
        for _, r in ref[ref.durum.isin(durumlar)].iterrows():
            satir.append(dict(deney=deney, deger=deger, strateji="S0", durum=r.durum, HC_yuzde=r.HC_yuzde,
                              GA95_alt=r.GA95_alt, GA95_ust=r.GA95_ust, baskin_ihlal=r.baskin_ihlal))
    r4 = a6oz[(a6oz.strateji == "S4")]
    for _, r in r4.iterrows():
        satir.append(dict(deney="kaynak_a6", deger="1.02", strateji="S0", durum=r.durum, HC_yuzde=r.HC_yuzde,
                          GA95_alt=r.GA95_alt, GA95_ust=r.GA95_ust, baskin_ihlal=r.baskin_ihlal))
    oz = pd.concat([pd.DataFrame(satir), olcut_analizi()], ignore_index=True)
    oz.to_csv(SONUC / "duyarlilik_ozet.csv", index=False, float_format="%.2f")
    grafikler(oz)
    pd.set_option("display.width", 200)
    print(oz.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
