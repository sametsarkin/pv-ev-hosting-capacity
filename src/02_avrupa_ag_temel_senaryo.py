"""Aşama 4 (giriş) – IEEE European LV Test Feeder, PV/EV yokken 24 saatlik temel senaryo.

55 konut, 1 dakikalık yük profilleri, 1440 adımlı zaman serisi (QSTS) güç akışı.
Kaydedilen büyüklükler: konut baralarındaki faz-nötr gerilimler, trafo yüklenmesi,
hat akımı / NormAmps oranı ve toplam şebeke çekişi.
"""
import matplotlib.pyplot as plt
import numpy as np
import opendssdirect as dss
import pandas as pd

from ortak import SONUC, avrupa_ag_yukle

V_ALT, V_UST = 0.90, 1.10  # EN 50160 ±%10 (EPDK değeriyle teyit edilecek)


def kur():
    avrupa_ag_yukle(dss)
    dss.Text.Command("Set Mode=Yearly Number=1 Stepsize=1m")
    dss.Text.Command("Set Hour=0 Sec=0")
    # Her yükün bağlı olduğu düğüm (bara.faz)
    yuk_dugum = {}
    for yuk in dss.Loads.AllNames():
        dss.Circuit.SetActiveElement(f"Load.{yuk}")
        yuk_dugum[yuk] = dss.CktElement.BusNames()[0].lower()
    return yuk_dugum


def calistir(n_adim: int = 1440) -> dict:
    yuk_dugum = kur()
    dss.Transformers.Name("tr1")
    tr_kva = dss.Transformers.kVA()
    hatlar = dss.Lines.AllNames()

    V = np.zeros((n_adim, len(yuk_dugum)))
    tr_yuk = np.zeros(n_adim)
    hat_maks = np.zeros(n_adim)
    hat_maks_ad = []
    p_top = np.zeros(n_adim)

    for t in range(n_adim):
        dss.Solution.Solve()
        dugum_v = dict(zip([n.lower() for n in dss.Circuit.AllNodeNames()], dss.Circuit.AllBusMagPu()))
        V[t] = [dugum_v[d] for d in yuk_dugum.values()]

        dss.Circuit.SetActiveElement("Transformer.tr1")
        s = np.array(dss.CktElement.Powers()[:6])  # 1. sargı, 3 faz (P,Q)
        tr_yuk[t] = np.hypot(s[0::2].sum(), s[1::2].sum()) / tr_kva * 100
        p_top[t] = -dss.Circuit.TotalPower()[0]

        en, ad = 0.0, ""
        dss.Lines.First()
        for _ in hatlar:
            oran = max(dss.CktElement.CurrentsMagAng()[0::2][:dss.CktElement.NumPhases()]) / dss.Lines.NormAmps()
            if oran > en:
                en, ad = oran, dss.Lines.Name()
            dss.Lines.Next()
        hat_maks[t] = en * 100
        hat_maks_ad.append(ad)

    return dict(V=V, yuklar=list(yuk_dugum), tr_yuk=tr_yuk, hat_maks=hat_maks,
                hat_maks_ad=hat_maks_ad, p_top=p_top, tr_kva=tr_kva)


if __name__ == "__main__":
    r = calistir()
    saat = np.arange(len(r["p_top"])) / 60
    V = r["V"]
    ihlal = int(((V < V_ALT) | (V > V_UST)).sum())
    t_tepe = int(np.argmax(r["p_top"]))

    ozet = pd.Series({
        "konut_sayisi": V.shape[1],
        "V_min_pu": V.min(), "V_maks_pu": V.max(),
        "gerilim_ihlali_adim_x_konut": ihlal,
        "tepe_yuk_kW": r["p_top"].max(),
        "tepe_saat": f"{t_tepe // 60:02d}:{t_tepe % 60:02d}",
        "trafo_kVA": r["tr_kva"], "trafo_maks_yuklenme_yuzde": r["tr_yuk"].max(),
        "hat_maks_yuklenme_yuzde": r["hat_maks"].max(),
        "en_yuklu_hat": r["hat_maks_ad"][int(np.argmax(r["hat_maks"]))],
    })
    print(ozet.to_string())
    ozet.to_csv(SONUC / "temel_senaryo_ozet.csv", header=False)
    pd.DataFrame(V, columns=r["yuklar"], index=saat).to_csv(SONUC / "temel_senaryo_gerilimler.csv",
                                                           float_format="%.5f", index_label="saat")

    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].fill_between(saat, V.min(1), V.max(1), alpha=0.3, label="Konut gerilim aralığı")
    ax[0].plot(saat, V.mean(1), label="Ortalama")
    for s in (V_ALT, V_UST):
        ax[0].axhline(s, color="r", ls="--", lw=1)
    ax[0].set_ylabel("Gerilim [pu]")
    ax[0].legend()
    ax[1].plot(saat, r["p_top"])
    ax[1].set_ylabel("Şebeke çekişi [kW]")
    ax[2].plot(saat, r["tr_yuk"], label=f"Trafo ({r['tr_kva']:.0f} kVA)")
    ax[2].plot(saat, r["hat_maks"], label="En yüklü hat (I/NormAmps)")
    ax[2].set_ylabel("Yüklenme [%]")
    ax[2].set_xlabel("Saat")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    ax[2].set_xticks(range(0, 25, 3))
    fig.suptitle("IEEE Avrupa AG şebekesi – temel senaryo (PV/EV yok)")
    fig.tight_layout()
    fig.savefig(SONUC / "temel_senaryo.png", dpi=200)
    print("Kaydedildi:", SONUC / "temel_senaryo.png")
