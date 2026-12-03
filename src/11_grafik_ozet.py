"""Grafik özet (graphical abstract) – Türkçe / İngilizce.

Kullanım:  python src/11_grafik_ozet.py [tr|en]   (varsayılan: ikisi de)
Çıktı:     results/sekiller/<dil>/Grafik_Ozet.pdf ve .png (300 dpi, ≈ 2200 px genişlik)

Elsevier: en az 1328 px genişlik, yatay, 13 cm genişlikte okunabilir.
Değerler results/azaltim_ozet.csv (ortak rastgele sayılı S0 ve stratejiler) ve
results/tekno_ekonomik_ozet.csv dosyalarından okunur.
"""
import importlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ortak import SONUC

s8 = importlib.import_module("08_yayin_sekilleri")
MAVI, TURUNCU, SU = s8.MAVI, s8.TURUNCU, s8.SU
MUREKKEP, IKINCIL, IZGARA = s8.MUREKKEP, s8.IKINCIL, s8.IZGARA

METIN = {
    "tr": dict(
        b1="1  Girdiler", b2="2  Olasılıksal HC", b3="3  Sonuçlar", sinir_b="Bağlayıcı sınırlar",
        g=[("AG besleyicisi", "IEEE Avrupa AG, 55 konut\nTürkiye 230/400 V tabanı"),
           ("PV üretimi", "Ankara, PVGIS-SARAH3"),
           ("EV şarjı", "Monte Carlo, TÜİK verisi")],
        cek=("≈ 880 bin günlük senaryo", "15 dk QSTS güç akışı\nP(ihlal) ≤ %5 → HC\n"
             "9 strateji, ortak rastgele sayılar"),
        sinir=[("PV", "öğle aşırı gerilimi"), ("EV", "akşam kablo yüklenmesi")],
        eksen="Barındırma kapasitesi (% konut)", temel="Temel",
        str={"PV": "S4 kaynak gerilimi 1,02 pu", "EV": "S1 yayılmış şarj", "PV+EV": "S6 kombine"},
        m1="Gerilim odaklı önlemler ≤ {} €/kWp·yıl; bataryalar ≥ {} €/kWp·yıl",
        m2="Batarya faydasını kapasite değil kontrol kuralı belirler",
    ),
    "en": dict(
        b1="1  Inputs", b2="2  Probabilistic HC", b3="3  Results", sinir_b="Binding limits",
        g=[("LV feeder", "IEEE European LV, 55 houses\nTurkish 230/400 V base"),
           ("PV generation", "Ankara, PVGIS-SARAH3"),
           ("EV charging", "Monte Carlo, TurkStat data")],
        cek=("≈ 880,000 daily scenarios", "15-min QSTS power flow\nP(violation) ≤ 5% → HC\n"
             "9 strategies compared with\ncommon random numbers"),
        sinir=[("PV", "midday overvoltage"), ("EV", "evening cable loading")],
        eksen="Hosting capacity (% of households)", temel="Base",
        str={"PV": "S4 source voltage 1.02 pu", "EV": "S1 spread charging", "PV+EV": "S6 combined"},
        m1="Voltage-oriented measures ≤ €{}/kWp·yr; batteries ≥ €{}/kWp·yr",
        m2="Control rule, not capacity, sets the grid value of batteries",
    ),
}
SECIM = {"PV": "S4", "EV": "S1", "PV+EV": "S6"}


def veriler():
    az = pd.read_csv(SONUC / "azaltim_ozet.csv")
    hc = az.set_index(["strateji", "durum"])["HC_yuzde"]
    satir = [(d, hc[("S0", d)], hc[(s, d)]) for d, s in SECIM.items()]
    return satir


def maliyet():
    return pd.read_csv(SONUC / "tekno_ekonomik_ozet.csv")


def ciz(dil: str, gerilim_maks: float, batarya_min: float):
    t = METIN[dil]
    y = s8.Yazici(dil)
    fig = plt.figure(figsize=(7.2, 3.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 51.4); ax.axis("off")

    def kutu(x, yy, w, h, fc, ec, lw=1.1):
        ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=lw))

    def baslik(x, yy, s, renk):
        ax.text(x, yy, s, fontsize=9, fontweight="bold", color=renk, va="bottom")

    def ok(x1, x2, yy):
        ax.add_patch(FancyArrowPatch((x1, yy), (x2, yy), arrowstyle="-|>", mutation_scale=12,
                                     color=IKINCIL, lw=1.4))

    # 1. girdiler
    X1, W1 = 1.0, 24.0
    baslik(X1, 46.2, t["b1"], "#3b7fc4")
    for i, (b, g) in enumerate(t["g"]):
        h = 10.4 if i == 0 else 8.6
        y0 = (35.6, 25.0, 14.4)[i]
        kutu(X1, y0, W1, h, "#eef5fd", "#84b9f3")
        ax.text(X1 + W1 / 2, y0 + h - 1.5, b, ha="center", va="top", fontsize=8.2, fontweight="bold",
                color=MUREKKEP)
        ax.text(X1 + W1 / 2, y0 + h - 4.6, g, ha="center", va="top", fontsize=7.2, color="#333333",
                linespacing=1.3)
    ok(X1 + W1 + 0.6, 29.0, 30.0)

    # 2. çekirdek
    X2, W2 = 29.4, 27.0
    baslik(X2, 46.2, t["b2"], IKINCIL)
    kutu(X2, 14.4, W2, 31.6, "#ffffff", "#666666")
    ax.text(X2 + W2 / 2, 43.6, t["cek"][0], ha="center", va="top", fontsize=9.2, fontweight="bold",
            color=MUREKKEP)
    ax.text(X2 + W2 / 2, 38.8, t["cek"][1], ha="center", va="top", fontsize=7.6, color="#333333",
            linespacing=1.45)
    # bağlayıcı sınırlar
    ax.plot([X2 + 2.0, X2 + W2 - 2.0], [25.6, 25.6], color="#d0d0d0", lw=0.8)
    ax.text(X2 + W2 / 2, 24.4, t["sinir_b"], ha="center", va="top", fontsize=7.4, color=IKINCIL,
            style="italic")
    for i, (d, s) in enumerate(t["sinir"]):
        yy = 19.6 - i * 3.4
        ax.plot([X2 + 2.4], [yy], marker="o", ms=6, color=s8.VARLIK[d], mec="white", mew=0.8)
        ax.text(X2 + 4.0, yy, f"{d} – {s}", va="center", fontsize=7.6, color=MUREKKEP)
    ok(X2 + W2 + 0.6, 61.0, 30.0)

    # 3. sonuçlar – dambıl grafiği
    baslik(62.0, 46.2, t["b3"], TURUNCU)
    a = fig.add_axes([0.665, 0.325, 0.315, 0.55])
    satir = veriler()
    for k, (d, v0, v1) in enumerate(satir):
        yy = len(satir) - 1 - k
        renk = s8.VARLIK[d]
        a.plot([v0, v1], [yy, yy], color=renk, lw=2.2, alpha=0.45, solid_capstyle="round", zorder=1)
        a.plot([v0], [yy], "o", ms=7, color="#9a9a9a", mec="white", mew=1.0, zorder=3)
        a.plot([v1], [yy], "o", ms=8, color=renk, mec="white", mew=1.0, zorder=3)
        a.text(v0, yy - 0.3, y.say(v0), ha="center", va="top", fontsize=7, color=IKINCIL)
        a.text(v1, yy - 0.3, y.say(v1), ha="center", va="top", fontsize=7.4, color=MUREKKEP,
               fontweight="bold")
        a.text(min(v1, 97), yy + 0.25, t["str"][d], ha="right" if v1 > 70 else "center", va="bottom",
               fontsize=7, color="#333333")
    a.set_yticks(range(len(satir)))
    a.set_yticklabels([d for d, _, _ in satir][::-1], fontsize=8, fontweight="bold")
    for lab, (d, _, _) in zip(a.get_yticklabels(), satir[::-1]):
        lab.set_color(s8.VARLIK[d])
    a.set_xlim(0, 105); a.set_ylim(-0.75, len(satir) - 0.35)
    a.set_xticks([0, 25, 50, 75, 100])
    a.tick_params(axis="x", labelsize=7); a.tick_params(axis="y", length=0)
    a.grid(axis="y", visible=False)
    a.set_xlabel(t["eksen"], fontsize=7.4)
    a.spines["left"].set_visible(False)
    a.plot([], [], "o", color="#9a9a9a", label=t["temel"])
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7, handletextpad=0.2,
             borderaxespad=0.1)

    # alt bant: ana mesajlar
    kutu(1.0, 1.0, 98.0, 8.4, "#fff3ec", TURUNCU, lw=1.0)
    ax.text(50, 7.0, t["m1"].format(y.say(gerilim_maks, 0), y.say(batarya_min, 0)), ha="center",
            va="center", fontsize=8.4, fontweight="bold", color=MUREKKEP)
    ax.text(50, 3.3, t["m2"], ha="center", va="center", fontsize=8.0, color="#333333")
    y.kaydet(fig, "Grafik_Ozet")


if __name__ == "__main__":
    te = maliyet()
    pv = te[(te.durum == "PV") & (te.senaryo == "temel")].set_index("strateji")["eur_birim_yil"]
    g_maks = pv[["S2", "S3", "S4", "S6"]].max()
    b_min = pv[["S5", "S5b", "S5c"]].min()
    print(f"gerilim odaklı maks {g_maks:.1f}, batarya min {b_min:.1f} €/kWp·yıl")
    diller = [d for d in sys.argv[1:] if d in METIN] or ["tr", "en"]
    for dil in diller:
        ciz(dil, gerilim_maks=g_maks, batarya_min=b_min)
