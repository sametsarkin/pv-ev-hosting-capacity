"""Aşama 8 – Yayın kalitesinde şekiller (Türkçe / İngilizce).

Kullanım:  python src/08_yayin_sekilleri.py [tr|en]   (varsayılan: ikisi de)
Çıktı:     results/sekiller/<dil>/Sekil_XX_<ad>.pdf ve .png (300 dpi)

Tüm şekiller mevcut sonuç dosyalarından üretilir; simülasyon yapılmaz (EV filo profili
için yalnızca ev_model örneklenir, saniyeler sürer).
Renkler: doğrulanmış referans kategorik palet, sabit sıra. Varlık renkleri tüm makalede
aynıdır: PV turuncu, EV mavi, PV+EV su yeşili. Gri tonlar = referans / temel durum.
"""
import importlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ev_model import EVParametreleri, kontrolsuz_profil, ornekle, yayilmis_profil
from ortak import SONUC, VERI
from pv_profil import pvgis_indir

a6 = importlib.import_module("06_azaltim_stratejileri")

# ---- palet ----------------------------------------------------------------------------
KAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MAVI, TURUNCU, SU, SARI, PEMBE, YESIL, MOR, KIRMIZI = KAT
VARLIK = {"PV": TURUNCU, "EV": MAVI, "PV+EV": SU}
ISARET = {"PV": "o", "EV": "s", "PV+EV": "^"}
MUREKKEP, IKINCIL, IZGARA, EKSEN = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SINIR = "#dc3c3d"          # sınır/eşik çizgileri (durum rengi: kritik)
TEK, CIFT = 3.5, 7.2      # sütun genişlikleri [inç]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": EKSEN,
    "axes.labelcolor": MUREKKEP, "xtick.color": IKINCIL, "ytick.color": IKINCIL,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 4, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

# ---- metinler -------------------------------------------------------------------------
M = {
    "tr": dict(
        pen="Penetrasyon (% konut)", pen_pv="PV penetrasyonu (% konut)", pen_ev="EV penetrasyonu (% konut)",
        p_ihlal="İhlal olasılığı (%)", hc="Barındırma kapasitesi (% konut)", saat="Saat",
        v="Gerilim (pu)", guc="Güç (kW)", kw_konut="Ortalama güç (kW/konut)",
        dugum="Düğüm", hata="Bağıl hata (%)", serbest="Kademeler serbest (9-6-9)",
        sabit="Kademeler referansa sabit (10-8-11)", ay="Ay", kwh_kwp="Üretim (kWh/kWp)", kw_kwp="PV gücü (kW/kWp)",
        aylar=["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"],
        mevsim={"kis": "Kış", "ilkbahar": "İlkbahar", "yaz": "Yaz", "sonbahar": "Sonbahar"},
        acik="açık", medyan="medyan", ev_enerji="Günlük şarj enerjisi (kWh)", frekans="Araç oranı (%)",
        temel_yuk="Konut temel yükü", pv4="PV (4 kWp, ilkbahar açık gün)", ev_kont="EV, kontrolsüz şarj",
        ev_yay="EV, yayılmış şarj", aralik="Konut gerilim aralığı (min–maks)", ort="Ortalama",
        sinir="Sınır", cekis="Şebeke çekişi (kW)", senaryo="Senaryo sayısı",
        kisma="Kısılan PV enerjisi (%)", kaynak="Kaynak gerilimi (pu)", gun="Temsili gün",
        temel="temel", ev_tek="EV-tek HC (% konut)",
        gunler={"kis": "Kış", "ilkbahar": "İlkb.", "yaz": "Yaz", "sonbahar": "Sonb."},
        ev_param={"sarj": "Şarj cihazı gücü", "mesafe": "Günlük mesafe (medyan)", "varis": "Ort. eve varış"},
        ev_uc={"sarj": ("tümü 3,7 kW", "tümü 7,4 kW"), "mesafe": ("24 km", "40 km"), "varis": ("17:00", "19:00")},
        olcut="İhlal ölçütü", hat="hat", strateji="Strateji", isi="İhlal olasılığı (%)",
        S={"S0": "S0 Temel", "S1": "S1 Yayılmış şarj", "S2": "S2 Volt-VAR", "S3": "S3 Volt-VAR + Volt-Watt",
           "S4": "S4 Kaynak 1,02 pu", "S5": "S5 Batarya, öz tüketim", "S5b": "S5b Batarya, tahminli tepe",
           "S5c": "S5c Batarya, ihracat sınırı", "S6": "S6 Kombine (S1+S3+S4)"},
        not100="100 = taranan aralıkta %5 eşiği aşılmadı",
        vuf="En büyük VUF, %95 yüzdelik (%)", vuf_sinir="EN 50160 sınırı (%2)",
        eur_kwp="Yıllık maliyet (€ / eklenen kWp·yıl)", eur_konut="Yıllık maliyet (€ / eklenen konut·yıl)",
        enerji_degeri="1 kWp'nin yıllık\nenerji değeri ({} €)",
    ),
    "en": dict(
        pen="Penetration (% of households)", pen_pv="PV penetration (% of households)",
        pen_ev="EV penetration (% of households)", p_ihlal="Violation probability (%)",
        hc="Hosting capacity (% of households)", saat="Hour of day", v="Voltage (pu)", guc="Power (kW)",
        kw_konut="Mean power (kW per household)", dugum="Node", hata="Relative error (%)",
        serbest="Free regulator taps (9-6-9)", sabit="Taps fixed to reference (10-8-11)", ay="Month",
        kwh_kwp="Yield (kWh/kWp)", kw_kwp="PV power (kW/kWp)",
        aylar=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        mevsim={"kis": "Winter", "ilkbahar": "Spring", "yaz": "Summer", "sonbahar": "Autumn"},
        acik="clear", medyan="median", ev_enerji="Daily charging energy (kWh)", frekans="Share of vehicles (%)",
        temel_yuk="Household base load", pv4="PV (4 kWp, clear spring day)", ev_kont="EV, uncontrolled",
        ev_yay="EV, spread charging", aralik="Household voltage range (min–max)", ort="Mean",
        sinir="Limit", cekis="Grid import (kW)", senaryo="Number of scenarios",
        kisma="Curtailed PV energy (%)", kaynak="Source voltage (pu)", gun="Representative day",
        temel="base", ev_tek="EV-only HC (% of households)",
        gunler={"kis": "Win.", "ilkbahar": "Spr.", "yaz": "Sum.", "sonbahar": "Aut."},
        ev_param={"sarj": "Charger power", "mesafe": "Daily distance (median)", "varis": "Mean arrival time"},
        ev_uc={"sarj": ("all 3.7 kW", "all 7.4 kW"), "mesafe": ("24 km", "40 km"), "varis": ("17:00", "19:00")},
        olcut="Violation criterion", hat="line", strateji="Strategy", isi="Violation probability (%)",
        S={"S0": "S0 Base case", "S1": "S1 Spread charging", "S2": "S2 Volt-VAR", "S3": "S3 Volt-VAR + Volt-Watt",
           "S4": "S4 Source 1.02 pu", "S5": "S5 Battery, self-consumption", "S5b": "S5b Battery, forecast peak",
           "S5c": "S5c Battery, export limit", "S6": "S6 Combined (S1+S3+S4)"},
        not100="100 = 5% threshold not exceeded in the scanned range",
        vuf="Maximum VUF, 95th percentile (%)", vuf_sinir="EN 50160 limit (2%)",
        eur_kwp="Annual cost (€ per added kWp·yr)", eur_konut="Annual cost (€ per added household·yr)",
        enerji_degeri="Annual energy value\nof 1 kWp (€{})",
    ),
}
DURUM_AD = {"tr": {"PV": "PV", "EV": "EV", "PV+EV": "PV+EV"}, "en": {"PV": "PV", "EV": "EV", "PV+EV": "PV+EV"}}
STR_SIRA = ["S0", "S1", "S2", "S3", "S4", "S5", "S5b", "S5c", "S6"]
STR_RENK = dict(zip(STR_SIRA, ["#191919"] + KAT))
STR_ISARET = dict(zip(STR_SIRA, ["o", "s", "D", "^", "v", "P", "X", "<", ">"]))


class Yazici:
    def __init__(self, dil: str):
        self.dil, self.m = dil, M[dil]
        self.klasor = SONUC / "sekiller" / dil
        self.klasor.mkdir(parents=True, exist_ok=True)

    def say(self, x, nd=1) -> str:
        s = f"{x:.{nd}f}"
        return s.replace(".", ",") if self.dil == "tr" else s

    def ondalik(self, fig):
        if self.dil != "tr":
            return
        f = FuncFormatter(lambda x, _: (f"{x:.10g}").replace(".", ","))
        for ax in fig.axes:
            for eksen in (ax.xaxis, ax.yaxis):
                if isinstance(eksen.get_major_formatter(), mpl.ticker.ScalarFormatter):
                    eksen.set_major_formatter(f)

    def kaydet(self, fig, ad: str):
        self.ondalik(fig)
        for uz in ("pdf", "png"):
            fig.savefig(self.klasor / f"{ad}.{uz}")
        plt.close(fig)
        print("  ", ad)


def panel(ax, harf):
    ax.text(-0.02, 1.04, f"({harf})", transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def wilson(p, n, z=1.96):
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return m - h, m + h


# ---- şekiller -------------------------------------------------------------------------
IS_AKISI = {
    "tr": dict(
        girdi="GİRDİLER", cekirdek="HC ÇEKİRDEĞİ", analiz="ANALİZLER",
        g=[("Model doğrulama", "IEEE 13 baralı besleyici\n35 düğüm, ort. hata %0,043"),
           ("AG test şebekesi", "IEEE Avrupa AG, 55 konut\n230/400 V tabana uyarlama\nkablo akım sınırları"),
           ("PV üretimi", "PVGIS-SARAH3, Ankara 2023\n8 temsili gün\n3 / 4 / 5 kWp, tek faz"),
           ("EV şarj talebi", "Monte Carlo davranış modeli\nTÜİK mesafe, 0,19 kWh/km\n3,7 / 7,4 kW, η = 0,88")],
        c=[("Senaryo üretimi", "k/55 konut, N tohum\niç içe PV/EV kümeleri\n(ortak rastgele sayılar)"),
           ("QSTS güç akışı", "OpenDSS, 96 × 15 dk\n3 faz dengesiz\nakıllı inverter kontrolü"),
           ("İhlal denetimi", "V > 1,10 / V < 0,90 pu\nI > I_anma, trafo > %100\nVUF > %2 (ek ölçüt)\nherhangi bir adımda"),
           ("Barındırma kapasitesi", "P(ihlal) ≤ α = %5\nenterpolasyon\nbootstrap %95 GA")],
        a=[("Temel durum", "PV, EV, PV+EV\nPV × EV ızgarası"),
           ("Azaltım stratejileri", "S1 akıllı şarj\nS2–S3 Volt-VAR / Volt-Watt\nS4 kaynak gerilimi\nS5 batarya (3 kural) · S6 kombine"),
           ("Duyarlılık", "gün · kaynak gerilimi\ntrafo · EV parametreleri\nihlal ölçütü · VUF"),
           ("Tekno-ekonomik", "365 günlük yıllık kısma\nyatırım + kısma maliyeti\n€ / eklenen HC birimi · yıl")],
        geri="ayar / parametre değişikliği",
    ),
    "en": dict(
        girdi="INPUTS", cekirdek="HC CORE", analiz="ANALYSES",
        g=[("Model validation", "IEEE 13-node feeder\n35 nodes, mean error 0.043%"),
           ("LV test network", "IEEE European LV, 55 houses\nadapted to 230/400 V base\ncable ampacities"),
           ("PV generation", "PVGIS-SARAH3, Ankara 2023\n8 representative days\n3 / 4 / 5 kWp, single-phase"),
           ("EV charging demand", "Monte Carlo behaviour model\nTurkStat mileage, 0.19 kWh/km\n3.7 / 7.4 kW, η = 0.88")],
        c=[("Scenario generation", "k/55 households, N seeds\nnested PV/EV sets\n(common random numbers)"),
           ("QSTS power flow", "OpenDSS, 96 × 15 min\nunbalanced 3-phase\nsmart-inverter control"),
           ("Violation check", "V > 1.10 / V < 0.90 pu\nI > I_rated, trafo > 100%\nVUF > 2% (additional)\nat any time step"),
           ("Hosting capacity", "P(violation) ≤ α = 5%\ninterpolation\nbootstrap 95% CI")],
        a=[("Base case", "PV, EV, PV+EV\nPV × EV grid"),
           ("Mitigation strategies", "S1 smart charging\nS2–S3 Volt-VAR / Volt-Watt\nS4 source voltage\nS5 battery (3 rules) · S6 combined"),
           ("Sensitivity", "day · source voltage\ntransformer · EV parameters\nviolation criterion · VUF"),
           ("Techno-economics", "365-day annual curtailment\ninvestment + curtailment cost\n€ per added HC unit · yr")],
        geri="setting / parameter change",
    ),
}


def s01_is_akisi(y: Yazici):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    t = IS_AKISI[y.dil]
    fig = plt.figure(figsize=(CIFT, 4.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.axis("off")
    stil = {"g": ("#eef5fd", "#84b9f3"), "c": ("#ffffff", "#666666"), "a": ("#fff3ec", "#f47230")}

    def kutu(x, yy, w, h, baslik, govde, tur):
        dolgu, kenar = stil[tur]
        ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=dolgu, ec=kenar, lw=1.1))
        ax.text(x + w / 2, yy + h - 1.6, baslik, ha="center", va="top", fontsize=7.4, fontweight="bold",
                color=MUREKKEP)
        ax.text(x + w / 2, yy + h - 5.0, govde, ha="center", va="top", fontsize=6.2, color="#333333",
                linespacing=1.25)

    def ok(x1, y1, x2, y2, **kw):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, shrinkA=0, shrinkB=1,
                                     color=kw.pop("renk", IKINCIL), lw=kw.pop("lw", 1.0), **kw))

    def bant(yy, metin):
        ax.text(1, yy, metin, fontsize=6.6, fontweight="bold", color=IKINCIL, va="bottom")

    def cizgi(xx, yy, renk=IKINCIL, lw=1.0, ls="-"):
        ax.plot(xx, yy, color=renk, lw=lw, ls=ls, solid_capstyle="butt")

    def dikey_bant(y0, y1, metin, renk):
        ax.add_patch(FancyBboxPatch((0.3, y0), 2.6, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=renk, ec="none"))
        ax.text(1.6, (y0 + y1) / 2, metin, rotation=90, ha="center", va="center", fontsize=6.2,
                fontweight="bold", color="white")

    X0, X1, gap = 4.5, 99.5, 2.2
    w = (X1 - X0 - 3 * gap) / 4
    xs = [X0 + i * (w + gap) for i in range(4)]
    orta = [x + w / 2 for x in xs]
    Y_G, Y_C, Y_A, H = 43.0, 22.5, 1.0, 13.5
    # 1. satır: girdiler
    dikey_bant(Y_G, Y_G + H, t["girdi"], "#84b9f3")
    for x, (b, g) in zip(xs, t["g"]):
        kutu(x, Y_G, w, H, b, g, "g")
    # girdi barası → senaryo üretimi ve güç akışı
    yb = 39.6
    for i, xm in enumerate(orta):
        cizgi([xm, xm], [Y_G, yb], ls=(0, (3, 2)) if i == 0 else "-")
    cizgi([orta[0], orta[3]], [yb, yb])
    ok(orta[0], yb, orta[0], Y_C + H)
    ok(orta[1], yb, orta[1], Y_C + H)
    # 2. satır: çekirdek
    dikey_bant(Y_C, Y_C + H, t["cekirdek"], "#666666")
    for x, (b, g) in zip(xs, t["c"]):
        kutu(x, Y_C, w, H, b, g, "c")
    for i in range(3):
        ok(xs[i] + w, Y_C + H / 2, xs[i + 1], Y_C + H / 2, renk=MUREKKEP, lw=1.3)
    # 3. satır: analizler
    wa, xa, oa, HA = w, xs, orta, 13.5
    dikey_bant(Y_A, Y_A + HA, t["analiz"], TURUNCU)
    for x, (b, g) in zip(xa, t["a"]):
        kutu(x, Y_A, wa, HA, b, g, "a")
    # HC → analizler (bara)
    yh = 19.6
    cizgi([orta[3], orta[3]], [Y_C, yh])
    cizgi([oa[0], orta[3]], [yh, yh])
    for xm in oa:
        ok(xm, yh, xm, Y_A + HA)
    # geri besleme: azaltım / duyarlılık / tekno-ekonomik → senaryo üretimi
    yf = 16.8
    xg = xs[0] + w * 0.22
    for i in (1, 2, 3):
        cizgi([oa[i] - wa * 0.3, oa[i] - wa * 0.3], [Y_A + HA, yf], renk=TURUNCU, ls=(0, (3, 2)))
    cizgi([xg, oa[3] - wa * 0.3], [yf, yf], renk=TURUNCU, ls=(0, (3, 2)))
    ok(xg, yf, xg, Y_C, renk=TURUNCU, ls=(0, (3, 2)))
    ax.text(oa[1] - wa * 0.3 - 1.0, yf + 0.5, t["geri"], fontsize=6, color=TURUNCU, ha="right", va="bottom",
            style="italic")
    y.kaydet(fig, "Sekil_01_is_akisi")


def s02_ieee13(y: Yazici):
    m = y.m
    a = pd.read_csv(SONUC / "ieee13_karsilastirma_serbest.csv")
    b = pd.read_csv(SONUC / "ieee13_karsilastirma_sabit_kademe.csv")
    fig, ax = plt.subplots(figsize=(CIFT, 2.4))
    x = np.arange(len(a))
    ax.bar(x - 0.2, a.bagil_hata_yuzde.abs(), 0.38, color=TURUNCU, label=m["serbest"])
    ax.bar(x + 0.2, b.bagil_hata_yuzde.abs(), 0.38, color=MAVI, label=m["sabit"])
    ax.set_xticks(x, a.dugum, rotation=90, fontsize=6.5)
    ax.set_xlim(-0.7, len(a) - 0.3)
    ax.set_ylabel(m["hata"])
    ax.set_xlabel(m["dugum"])
    ax.grid(axis="x", visible=False)
    ort_a, ort_b = a.bagil_hata_yuzde.abs().mean(), b.bagil_hata_yuzde.abs().mean()
    ort = "ort." if y.dil == "tr" else "mean"
    ax.bar([np.nan], [np.nan])  # yer tutucu yok
    h, _ = ax.get_legend_handles_labels()
    yz = (lambda v: f"%{y.say(v, 3)}") if y.dil == "tr" else (lambda v: f"{y.say(v, 3)}%")
    ax.legend(h[:2], [f"{m['serbest']} – {ort} {yz(ort_a)}", f"{m['sabit']} – {ort} {yz(ort_b)}"],
              loc="upper left", ncol=2, bbox_to_anchor=(0, 1.13))
    ax.set_ylim(0, 1.45)
    y.kaydet(fig, "Sekil_02_ieee13_dogrulama")


def s03_pv(y: Yazici):
    m = y.m
    saatlik = pvgis_indir()
    aylik = saatlik.resample("ME").sum()
    gunler = pd.read_csv(VERI / "pv" / "ankara_temsili_gunler_1dk.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(CIFT, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax[0].bar(range(12), aylik.values, color=TURUNCU, width=0.7)
    ax[0].set_xticks(range(12), m["aylar"], rotation=90)
    ax[0].set_ylabel(m["kwh_kwp"])
    ax[0].grid(axis="x", visible=False)
    ax[0].text(0.02, 0.97, f"{y.say(saatlik.sum(), 0)} kWh/kWp·{'yıl' if y.dil == 'tr' else 'yr'}",
               transform=ax[0].transAxes, va="top", fontsize=7, color=IKINCIL)
    saat = gunler.index.values / 60
    for renk, mev in zip([MAVI, SU, TURUNCU, SARI], ["kis", "ilkbahar", "yaz", "sonbahar"]):
        for tip, ls in (("acik", "-"), ("medyan", "--")):
            ax[1].plot(saat, gunler[f"{mev}_{tip}"], color=renk, ls=ls, lw=1.3,
                       label=f"{m['mevsim'][mev]}, {m[tip]}")
    ax[1].set_xlim(4, 21)
    ax[1].set_xticks(range(4, 22, 2))
    ax[1].set_xlabel(m["saat"])
    ax[1].set_ylabel(m["kw_kwp"])
    ax[1].legend(ncol=2, loc="upper left", fontsize=6.3)
    ax[1].set_ylim(0, 1.45)
    ax[1].set_yticks(np.arange(0, 1.01, 0.2))
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout()
    y.kaydet(fig, "Sekil_03_pv_profilleri")


def s04_ev(y: Yazici):
    m = y.m
    rng = np.random.default_rng(1)
    p = EVParametreleri()
    o = ornekle(20000, p, rng)
    fig, ax = plt.subplots(1, 2, figsize=(CIFT, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
    e = o["enerji_sebeke_kwh"]
    ax[0].hist(e, bins=np.arange(0, 41, 1.5), color=MAVI, weights=np.full(len(e), 100 / len(e)),
               edgecolor="white", linewidth=0.6)
    ax[0].axvline(e.mean(), color=MUREKKEP, lw=1, ls="--")
    ax[0].text(e.mean() + 0.8, ax[0].get_ylim()[1] * 0.92,
               f"{'ort.' if y.dil == 'tr' else 'mean'} {y.say(e.mean(), 1)} kWh", fontsize=7)
    ax[0].set_xlabel(m["ev_enerji"]); ax[0].set_ylabel(m["frekans"])
    ax[0].grid(axis="x", visible=False)
    # Konut başına ortalama profiller (15 dk)
    temel = _temel_yuk_1dk_toplam().reshape(96, 15).mean(1) / 55
    pv = pd.read_csv(VERI / "pv" / "ankara_temsili_gunler_1dk.csv", index_col=0)["ilkbahar_acik"].values
    pv15 = 4 * pv.reshape(96, 15).mean(1)
    kont = kontrolsuz_profil(o).mean(0).reshape(96, 15).mean(1)
    yay = yayilmis_profil(o).mean(0).reshape(96, 15).mean(1)
    t = (np.arange(96) + 0.5) / 4
    ax[1].fill_between(t, 0, pv15, color=TURUNCU, alpha=0.25, lw=0)
    ax[1].plot(t, pv15, color=TURUNCU, label=m["pv4"])
    ax[1].plot(t, kont, color=MAVI, label=m["ev_kont"])
    ax[1].plot(t, yay, color=MAVI, ls="--", label=m["ev_yay"])
    ax[1].plot(t, temel, color="#8a8a8a", lw=1.2, label=m["temel_yuk"])
    ax[1].set_xlim(0, 24); ax[1].set_xticks(range(0, 25, 3))
    ax[1].set_xlabel(m["saat"]); ax[1].set_ylabel(m["kw_konut"])
    ax[1].legend(loc="upper left", ncol=2)
    ax[1].set_ylim(0, 4.9); ax[1].set_yticks(range(0, 5))
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout()
    y.kaydet(fig, "Sekil_04_ev_ve_zamansal_ayrisma")


def s05_temel(y: Yazici):
    m = y.m
    v = pd.read_csv(SONUC / "temel_senaryo_gerilimler.csv", index_col=0)
    saat = v.index.values
    fig, ax = plt.subplots(2, 1, figsize=(CIFT, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax[0].fill_between(saat, v.min(1), v.max(1), color=MAVI, alpha=0.25, lw=0, label=m["aralik"])
    ax[0].plot(saat, v.mean(1), color=MAVI, lw=1.2, label=m["ort"])
    ax[0].axhline(1.10, color=SINIR, lw=1, ls="--")
    ax[0].text(0.3, 1.103, f"{m['sinir']} 1,10 pu" if y.dil == "tr" else f"{m['sinir']} 1.10 pu",
               color=SINIR, fontsize=7, va="bottom")
    ax[0].set_ylim(0.96, 1.12)
    ax[0].set_ylabel(m["v"])
    ax[0].legend(loc="lower left", ncol=2)
    yuk = _temel_yuk_1dk_toplam()
    ax[1].plot(np.arange(1440) / 60, yuk, color="#8a8a8a", lw=1)
    ax[1].set_ylabel(m["cekis"]); ax[1].set_xlabel(m["saat"])
    ax[1].set_xlim(0, 24); ax[1].set_xticks(range(0, 25, 3))
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout()
    y.kaydet(fig, "Sekil_05_temel_senaryo")


def _temel_yuk_1dk_toplam():
    import re
    from ortak import AGLAR
    k = AGLAR / "EuropeanLV"
    sekil = dict(re.findall(r"Loadshape\.(\S+).*?file=(\S+?)\)", (k / "LoadShapes.txt").read_text()))
    pr = [np.loadtxt(k / sekil[mm.group(1)]) for satir in (k / "Loads.txt").read_text().splitlines()
          if (mm := re.search(r"Yearly=(\S+)", satir))]
    return np.array(pr).sum(0)


def s06_hc_egriler(y: Yazici):
    m = y.m
    p = pd.read_csv(SONUC / "hc_ince_olasilik.csv")
    oz = pd.read_csv(SONUC / "hc_ince_ozet.csv").set_index("durum")
    n = 1000
    fig, ax = plt.subplots(figsize=(CIFT, 2.8))
    for du in ["PV", "EV", "PV+EV"]:
        d = p[p.durum == du].sort_values("k")
        x = d.k / 55 * 100
        lo, hi = wilson(d.herhangi.values, n)
        ax.fill_between(x, lo * 100, hi * 100, color=VARLIK[du], alpha=0.18, lw=0)
        ax.plot(x, d.herhangi * 100, color=VARLIK[du], marker=ISARET[du], ms=3.2, label=du)
        h = oz.loc[du]
        ax.errorbar(h.HC_yuzde, 5, xerr=[[h.HC_yuzde - h.GA95_alt], [h.GA95_ust - h.HC_yuzde]],
                    fmt="none", ecolor=VARLIK[du], elinewidth=2.2, capsize=0, alpha=0.9)
    ax.axhline(5, color=SINIR, lw=1, ls="--")
    ax.text(10, 5.8, "α = %5" if y.dil == "tr" else "α = 5%", color=SINIR, fontsize=7)
    ax.set_xlim(9, 55); ax.set_ylim(0, 60)
    ax.set_xlabel(m["pen"]); ax.set_ylabel(m["p_ihlal"])
    metin = "   ".join(f"{du}: {y.say(oz.loc[du].HC_yuzde)} [{y.say(oz.loc[du].GA95_alt)}–{y.say(oz.loc[du].GA95_ust)}]"
                       for du in ["PV", "EV", "PV+EV"])
    ax.text(0.01, 0.97, "HC " + ("[%95 GA]" if y.dil == "tr" else "[95% CI]") + ":  " + metin,
            transform=ax.transAxes, va="top", fontsize=7, color=MUREKKEP)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62))
    fig.tight_layout()
    y.kaydet(fig, "Sekil_06_hc_egrileri")


def s07_isi(y: Yazici):
    m = y.m
    d = pd.read_csv(SONUC / "hc_ihlal_olasiligi.csv")
    t = d.pivot(index="ev_oran", columns="pv_oran", values="herhangi") * 100
    fig, ax = plt.subplots(figsize=(TEK + 0.6, 3.2))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "mavi", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    im = ax.imshow(t.values, origin="lower", cmap=cmap, vmin=0, vmax=100, aspect="auto",
                   extent=[-5, 105, -5, 105])
    for i, ev in enumerate(t.index):
        for j, pv in enumerate(t.columns):
            v = t.values[i, j]
            ax.text(pv * 100, ev * 100, f"{v:.0f}", ha="center", va="center", fontsize=5.2,
                    color="white" if v > 55 else MUREKKEP)
    x = t.columns.values * 100; yy = t.index.values * 100
    ax.contour(x, yy, t.values, levels=[5], colors=[SINIR], linewidths=1.2)
    ax.set_xticks(range(0, 101, 20)); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel(m["pen_pv"]); ax.set_ylabel(m["pen_ev"])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(m["isi"]); cb.outline.set_visible(False)
    y.kaydet(fig, "Sekil_07_pv_ev_isi_haritasi")


def s08_yakinsama(y: Yazici):
    m = y.m
    d = pd.read_csv(SONUC / "hc_ince_ham.csv")
    fig, ax = plt.subplots(figsize=(TEK, 2.4))
    nler = list(range(50, 1001, 50))
    for du in ["PV", "EV", "PV+EV"]:
        mm = d[d.durum == du].pivot(index="tohum", columns="k", values="herhangi").astype(float)
        x = mm.columns.values / 55 * 100
        h = [a6.hc_enterpole(x, mm.values[:n].mean(0)) for n in nler]
        ax.plot(nler, h, color=VARLIK[du], marker=ISARET[du], ms=2.8, label=du)
        ax.axhspan(h[-1] - 0.5, h[-1] + 0.5, color=VARLIK[du], alpha=0.10, lw=0)
    ax.set_xlabel(m["senaryo"]); ax.set_ylabel(m["hc"])
    ax.legend(ncol=3, loc="upper right")
    ax.set_ylim(24, 36)
    y.kaydet(fig, "Sekil_08_yakinsama")


def s09_strateji_hc(y: Yazici):
    m = y.m
    oz = pd.read_csv(SONUC / "azaltim_ozet.csv")
    fig, ax = plt.subplots(figsize=(CIFT, 4.0))
    gen = 0.26
    for j, du in enumerate(["PV", "EV", "PV+EV"]):
        o = oz[oz.durum == du].set_index("strateji").loc[STR_SIRA]
        yy = np.arange(len(STR_SIRA)) + (j - 1) * gen
        ax.barh(yy, o.HC_yuzde, gen * 0.92, color=VARLIK[du], label=du,
                xerr=[o.HC_yuzde - o.GA95_alt, o.GA95_ust - o.HC_yuzde],
                error_kw=dict(ecolor=MUREKKEP, elinewidth=0.7, capsize=1.5))
        for yi, h, hi in zip(yy, o.HC_yuzde, o.GA95_ust):
            ax.text(max(h, hi) + 1.0, yi, y.say(h, 1), va="center", fontsize=6.2, color=MUREKKEP)
    ax.set_yticks(range(len(STR_SIRA)), [m["S"][k] for k in STR_SIRA])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel(m["hc"])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=3, bbox_to_anchor=(1, -0.2))
    ax.text(0, -0.14, m["not100"], transform=ax.transAxes, fontsize=6.5, color=IKINCIL)
    y.kaydet(fig, "Sekil_09_strateji_hc")


def s10_strateji_egriler(y: Yazici):
    m = y.m
    fig, ax = plt.subplots(1, 3, figsize=(CIFT, 2.9), sharey=True)
    for a, du, harf in zip(ax, ["PV", "EV", "PV+EV"], "abc"):
        for kod in STR_SIRA:
            df = pd.read_csv(a6.KLASOR / f"ham_{kod}.csv")
            p = df[df.durum == du].groupby("k").herhangi.mean()
            a.plot(p.index / 55 * 100, p * 100, color=STR_RENK[kod], marker=STR_ISARET[kod], ms=2.6,
                   lw=1.6 if kod == "S0" else 1.1, ls="--" if kod == "S0" else "-", label=m["S"][kod])
        a.axhline(5, color=SINIR, lw=0.9, ls="--")
        a.set_title(du, fontweight="bold")
        a.set_xlabel(m["pen"]); a.set_xlim(0, 100); a.set_xticks(range(0, 101, 25))
        panel(a, harf)
    ax[0].set_ylabel(m["p_ihlal"])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.13), fontsize=6.5)
    fig.tight_layout()
    y.kaydet(fig, "Sekil_10_strateji_egrileri")


def s11_kisma(y: Yazici):
    m = y.m
    fig, ax = plt.subplots(figsize=(TEK, 2.4))
    for kod in ("S3", "S6"):
        df = pd.read_csv(a6.KLASOR / f"ham_{kod}.csv")
        d = df[df.durum == "PV"].groupby("k")[["kisilan_enerji_kwh", "pv_enerji_kwh"]].sum()
        x = d.index / 55 * 100
        yv = 100 * d.kisilan_enerji_kwh / d.pv_enerji_kwh
        ax.plot(x, yv, color=STR_RENK[kod], marker=STR_ISARET[kod], ms=2.8)
        ax.text(x[-1] + 1, yv.iloc[-1], m["S"][kod].split(" ")[0], va="center", fontsize=7, color=MUREKKEP)
        hc = pd.read_csv(SONUC / "azaltim_ozet.csv").query("strateji == @kod and durum == 'PV'").HC_yuzde.iloc[0]
        ax.plot([hc], [np.interp(hc, x, yv)], marker="o", ms=6, mfc="white", mec=STR_RENK[kod], mew=1.4)
    ax.set_xlabel(m["pen_pv"]); ax.set_ylabel(m["kisma"])
    ax.set_xlim(0, 106)
    ax.text(0.02, 0.95, ("○ = HC noktası" if y.dil == "tr" else "○ = HC point"), transform=ax.transAxes,
            va="top", fontsize=7, color=IKINCIL)
    y.kaydet(fig, "Sekil_11_kisma")


def s12_duyarlilik(y: Yazici):
    m = y.m
    oz = pd.read_csv(SONUC / "duyarlilik_ozet.csv", dtype={"deger": str})
    fig, ax = plt.subplots(2, 2, figsize=(CIFT, 5.2))
    ax = ax.ravel()
    # (a) kaynak gerilimi
    k = oz[oz.deney.isin(["kaynak", "kaynak_a6"])].copy()
    k["u"] = k.deger.astype(float)
    for du in ["PV", "EV", "PV+EV"]:
        d = k[k.durum == du].sort_values("u")
        ax[0].errorbar(d.u, d.HC_yuzde, yerr=[d.HC_yuzde - d.GA95_alt, d.GA95_ust - d.HC_yuzde],
                       color=VARLIK[du], marker=ISARET[du], ms=3.5, capsize=2, elinewidth=0.8, label=du)
    ax[0].axvline(1.05, color=IKINCIL, lw=0.8, ls=":")
    ax[0].text(1.0505, 63, m["temel"], fontsize=6.5, color=IKINCIL)
    ax[0].set_xlabel(m["kaynak"]); ax[0].set_ylabel(m["hc"]); ax[0].set_ylim(0, 68)
    ax[0].legend(loc="lower left")
    # (b) temsili gün
    g = oz[oz.deney == "gun"]
    sira = [f"{s}_{t}" for s in ["kis", "ilkbahar", "yaz", "sonbahar"] for t in ["acik", "medyan"]]
    x = np.arange(len(sira))
    for j, du in enumerate(["PV", "PV+EV"]):
        d = g[g.durum == du].set_index("deger").loc[sira]
        ax[1].bar(x + (j - 0.5) * 0.4, d.HC_yuzde, 0.38, color=VARLIK[du], label=du,
                  yerr=[d.HC_yuzde - d.GA95_alt, d.GA95_ust - d.HC_yuzde],
                  error_kw=dict(ecolor=MUREKKEP, elinewidth=0.6, capsize=1.2))
    ax[1].set_xticks(x, [f"{m['mevsim'][s.split('_')[0]]} {m[s.split('_')[1]]}" for s in sira], fontsize=6.5,
                     rotation=35, ha="right", rotation_mode="anchor")
    ax[1].set_ylabel(m["hc"]); ax[1].grid(axis="x", visible=False); ax[1].set_ylim(0, 62)
    ax[1].legend(loc="upper right", ncol=2)
    # (c) EV parametreleri – tornado
    e = oz[oz.deney == "ev"].set_index("deger")
    taban = oz[(oz.deney == "ev_a6")].HC_yuzde.iloc[0]
    satirlar = [("sarj", "sarj_3.7", "sarj_7.4"), ("mesafe", "mesafe_24", "mesafe_40"), ("varis", "varis_17", "varis_19")]
    for i, (ad, dusuk, yuksek) in enumerate(satirlar):
        for deger, renk, uc in ((dusuk, "#84b9f3", 0), (yuksek, MAVI, 1)):
            h = e.loc[deger].HC_yuzde
            ax[2].barh(i, h - taban, left=taban, color=renk, height=0.5)
            ax[2].text(h + (0.8 if h >= taban else -0.8), i + (0.28 if uc == 0 else -0.28),
                       f"{m['ev_uc'][ad][uc]}: {y.say(h)}", ha="left" if h >= taban else "right",
                       va="center", fontsize=6.3, color=MUREKKEP)
    ax[2].axvline(taban, color=MUREKKEP, lw=1)
    ax[2].text(taban + 0.5, 2.62, f"{m['temel']} {y.say(taban)}", fontsize=6.5)
    ax[2].set_yticks(range(3), [m["ev_param"][s[0]] for s in satirlar])
    ax[2].set_xlim(10, 68); ax[2].set_ylim(2.8, -0.6)
    ax[2].set_xlabel(m["ev_tek"]); ax[2].grid(axis="y", visible=False)
    # (d) ihlal ölçütü
    o = oz[oz.deney == "olcut"]
    kriter = list(dict.fromkeys(o.deger))
    x = np.arange(len(kriter))
    for j, du in enumerate(["PV", "EV", "PV+EV"]):
        d = o[o.durum == du].set_index("deger").loc[kriter]
        ax[3].bar(x + (j - 1) * 0.27, d.HC_yuzde, 0.26, color=VARLIK[du], label=du,
                  yerr=[d.HC_yuzde - d.GA95_alt, d.GA95_ust - d.HC_yuzde],
                  error_kw=dict(ecolor=MUREKKEP, elinewidth=0.6, capsize=1.2))
    etk = []
    for kr in kriter:
        vv, hh = kr.replace("V<=", "").split(", hat<=")
        hh = hh.rstrip("%")
        etk.append(f"V ≤ {y.say(float(vv), 2)}; {m['hat']} ≤ " + (f"%{hh}" if y.dil == "tr" else f"{hh}%"))
    ax[3].set_xticks(x, etk, fontsize=6.3, rotation=35, ha="right", rotation_mode="anchor")
    ax[3].set_ylabel(m["hc"]); ax[3].grid(axis="x", visible=False); ax[3].set_ylim(0, 50)
    ax[3].legend(loc="upper left", ncol=3)
    for a, h in zip(ax, "abcd"):
        panel(a, h)
    fig.tight_layout()
    y.kaydet(fig, "Sekil_12_duyarlilik")


def s13_strateji_gun(y: Yazici):
    m = y.m
    oz = pd.read_csv(SONUC / "duyarlilik_ozet.csv")
    a6oz = pd.read_csv(SONUC / "azaltim_ozet.csv")
    gunler = ["ilkbahar_acik", "yaz_acik", "kis_acik", "ilkbahar_medyan"]
    fig, ax = plt.subplots(1, 2, figsize=(CIFT, 2.5), sharey=True)
    for a, du, harf in zip(ax, ["PV", "PV+EV"], "ab"):
        for i, kod in enumerate(["S5b", "S5c", "S6"]):
            hv, lo, hi = [], [], []
            for g in gunler:
                if g == "ilkbahar_acik":
                    r = a6oz[(a6oz.strateji == kod) & (a6oz.durum == du)].iloc[0]
                else:
                    r = oz[(oz.deney == "gun_str") & (oz.deger == g) & (oz.strateji == kod) & (oz.durum == du)].iloc[0]
                hv.append(r.HC_yuzde); lo.append(r.GA95_alt); hi.append(r.GA95_ust)
            x = np.arange(len(gunler)) + (i - 1) * 0.22
            hv, lo, hi = map(np.array, (hv, lo, hi))
            a.errorbar(x, hv, yerr=[hv - lo, hi - hv], fmt=STR_ISARET[kod], color=STR_RENK[kod], ms=5,
                       capsize=2, elinewidth=0.8, label=m["S"][kod])
        a.set_xticks(range(len(gunler)), [f"{m['gunler'][g.split('_')[0]]}\n{m[g.split('_')[1]]}" for g in gunler])
        a.set_title(du, fontweight="bold"); a.set_ylim(0, 108); a.grid(axis="x", visible=False)
        panel(a, harf)
    ax[0].set_ylabel(m["hc"])
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    y.kaydet(fig, "Sekil_13_strateji_gun")


def s14_dengesizlik(y: Yazici):
    m = y.m
    klasor = SONUC / "dengesizlik"
    fig, ax = plt.subplots(1, 2, figsize=(CIFT, 2.6), sharey=True)
    for a, du, kodlar, harf in zip(ax, ["EV", "PV+EV"], [["S0", "S1"], ["S0", "S2", "S3", "S6"]], "ab"):
        for kod in kodlar:
            df = pd.read_csv(klasor / f"ham_{kod}.csv")
            g = df[df.durum == du].groupby("k").vuf_maks
            a.plot(g.mean().index / 55 * 100, g.quantile(0.95), color=STR_RENK[kod], marker=STR_ISARET[kod],
                   ms=2.6, lw=1.6 if kod == "S0" else 1.1, ls="--" if kod == "S0" else "-", label=m["S"][kod])
        a.axhline(2.0, color=SINIR, lw=0.9, ls="--")
        a.text(2, 2.06, m["vuf_sinir"], fontsize=6.5, color=SINIR, va="bottom")
        a.set_title(du, fontweight="bold")
        a.set_xlabel(m["pen"]); a.set_xlim(0, 100); a.set_xticks(range(0, 101, 25)); a.set_ylim(0, 3.2)
        a.legend(loc="lower right")
        panel(a, harf)
    ax[0].set_ylabel(m["vuf"])
    fig.tight_layout()
    y.kaydet(fig, "Sekil_14_dengesizlik")


def s15_tekno_ekonomik(y: Yazici):
    m = y.m
    oz = pd.read_csv(SONUC / "tekno_ekonomik_ozet.csv")
    fig, ax = plt.subplots(1, 2, figsize=(CIFT, 2.9))
    for a, du, birim, harf in zip(ax, ["PV", "PV+EV"], [m["eur_kwp"], m["eur_konut"]], "ab"):
        d = oz[(oz.durum == du)].pivot(index="strateji", columns="senaryo", values="eur_birim_yil")
        kodlar = [k for k in STR_SIRA if k in d.index and np.isfinite(d.loc[k, "temel"])]
        d = d.loc[kodlar]
        yy = np.arange(len(kodlar))
        tabana = np.maximum(d.temel.values, 0.05)
        a.barh(yy, tabana, 0.6, color=[STR_RENK[k] for k in kodlar], alpha=0.85)
        a.errorbar(tabana, yy, xerr=[tabana - np.maximum(d.dusuk.values, 0.05),
                                     np.maximum(d.yuksek.values, 0.05) - tabana],
                   fmt="none", ecolor=MUREKKEP, elinewidth=0.7, capsize=2)
        for yi, v, hi in zip(yy, d.temel.values, d.yuksek.values):
            a.text(max(hi, 0.05) * 1.25, yi, y.say(v, 0) if v >= 0.5 else "≈0", va="center", fontsize=6.3)
        a.set_xscale("log")
        if du == "PV":
            deger = pvgis_indir().sum() * 60 / 1000          # 1 kWp'nin yıllık enerji değeri (temel fiyat)
            a.axvline(deger, color=IKINCIL, lw=0.9, ls=":")
            a.text(deger * 1.15, 1.0, m["enerji_degeri"].format(y.say(deger, 0)), fontsize=6.2,
                   color=IKINCIL, va="top", transform=mpl.transforms.blended_transform_factory(a.transData, a.transAxes))
        a.set_yticks(yy, [m["S"][k] for k in kodlar], fontsize=6.5)
        a.invert_yaxis()
        a.set_xlabel(birim)
        a.set_title(du, fontweight="bold")
        a.grid(axis="y", visible=False)
        a.set_xlim(0.03, 2e4)
        panel(a, harf)
    fig.tight_layout()
    y.kaydet(fig, "Sekil_15_tekno_ekonomik")


SEKILLER = [s01_is_akisi, s02_ieee13, s03_pv, s04_ev, s05_temel, s06_hc_egriler, s07_isi, s08_yakinsama,
            s09_strateji_hc, s10_strateji_egriler, s11_kisma, s12_duyarlilik, s13_strateji_gun,
            s14_dengesizlik, s15_tekno_ekonomik]

if __name__ == "__main__":
    diller = [a for a in sys.argv[1:] if a in M] or ["tr", "en"]
    for dil in diller:
        print(f"[{dil}]")
        yz = Yazici(dil)
        for f in SEKILLER:
            f(yz)
