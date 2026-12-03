"""Ortak rastgele sayıların (CRN) strateji karşılaştırmasına katkısının nicelenmesi.

Yeni simülasyon yapılmaz; Aşama 6 ham sonuçları (results/azaltim/ham_<kod>.csv) kullanılır.
Her strateji s ve durum d için HC kazancı Δ = HC_s − HC_S0 hesaplanır ve iki bootstrap ile
%95 güven aralığı (GA) çıkarılır:

  * eşleştirilmiş: S0 ve s için AYNI tohum (senaryo) indisleri yeniden örneklenir
    → stratejilerin aynı senaryo kümesinde çözüldüğü mevcut tasarım (CRN);
  * bağımsız: S0 ve s için tohumlar BAĞIMSIZ yeniden örneklenir
    → her stratejinin ayrı rastgele senaryolarla çözüldüğü geleneksel tasarımın eşdeğeri.

Bir tohum, iç içe PV/EV kümeleri nedeniyle tüm penetrasyon eğrisini temsil eder; bu yüzden
yeniden örnekleme birimi tohumdur (satır = eğri). Varyans oranı σ²_bağımsız / σ²_eşleştirilmiş,
aynı kesinliğe bağımsız tasarımla ulaşmak için gereken senaryo sayısı çarpanıdır.

Çıktı: results/ortak_rastgele_ozet.csv
"""
import importlib

import numpy as np
import pandas as pd

from ortak import SONUC

a6 = importlib.import_module("06_azaltim_stratejileri")
B = 2000


def matris(df: pd.DataFrame, durum: str) -> tuple[np.ndarray, np.ndarray]:
    d = df[df.durum == durum]
    m = d.pivot(index="tohum", columns="k", values="herhangi").astype(float).sort_index()
    return m.columns.values / a6.N_KONUT * 100, m.values


def hc(x, m, idx):
    return a6.hc_enterpole(x, m[idx].mean(0))


def main():
    veriler = {kod: pd.read_csv(a6.KLASOR / f"ham_{kod}.csv") for kod in a6.STRATEJILER}
    rng = np.random.default_rng(1)
    satir = []
    for durum in a6.DURUMLAR:
        x, m0 = matris(veriler["S0"], durum)
        n = len(m0)
        tum = np.arange(n)
        # aynı indis dizileri tüm stratejilerde kullanılır (karşılaştırma tutarlı olsun)
        I = rng.integers(0, n, (B, n))
        J = rng.integers(0, n, (B, n))
        hc0_I = np.array([hc(x, m0, i) for i in I])
        hc0_J = np.array([hc(x, m0, j) for j in J])
        for kod in a6.STRATEJILER:
            if kod == "S0":
                continue
            _, ms = matris(veriler[kod], durum)
            delta = hc(x, ms, tum) - hc(x, m0, tum)
            ayni = np.array_equal(ms, m0)
            hcs_I = np.array([hc(x, ms, i) for i in I])
            d_es = hcs_I - hc0_I                 # eşleştirilmiş: aynı indisler
            d_bg = hcs_I - hc0_J                 # bağımsız: S0 başka indislerle
            ga_es = np.percentile(d_es, [2.5, 97.5])
            ga_bg = np.percentile(d_bg, [2.5, 97.5])
            v_es, v_bg = d_es.var(ddof=1), d_bg.var(ddof=1)
            satir.append({
                "strateji": kod, "durum": durum, "delta_HC": delta, "etkisiz": ayni,
                "es_alt": ga_es[0], "es_ust": ga_es[1], "es_genislik": ga_es[1] - ga_es[0],
                "bg_alt": ga_bg[0], "bg_ust": ga_bg[1], "bg_genislik": ga_bg[1] - ga_bg[0],
                "genislik_orani": (ga_bg[1] - ga_bg[0]) / (ga_es[1] - ga_es[0])
                if ga_es[1] > ga_es[0] else np.inf,
                "varyans_orani": v_bg / v_es if v_es > 0 else np.inf,
                "es_anlamli": not (ga_es[0] <= 0 <= ga_es[1]),
                "bg_anlamli": not (ga_bg[0] <= 0 <= ga_bg[1]),
            })
            print(f"{kod:4s} {durum:6s} Δ={delta:6.2f}  eşl. [{ga_es[0]:6.2f},{ga_es[1]:6.2f}]  "
                  f"bağ. [{ga_bg[0]:6.2f},{ga_bg[1]:6.2f}]  {'etkisiz' if ayni else ''}", flush=True)
    oz = pd.DataFrame(satir)
    oz.to_csv(SONUC / "ortak_rastgele_ozet.csv", index=False, float_format="%.3f")

    e = oz[~oz.etkisiz & np.isfinite(oz.varyans_orani)]
    print("\nEtkili karşılaştırma sayısı:", len(e), "/", len(oz))
    print("GA genişlik oranı (bağımsız/eşleştirilmiş): medyan {:.2f}, min {:.2f}, maks {:.2f}".format(
        e.genislik_orani.median(), e.genislik_orani.min(), e.genislik_orani.max()))
    print("Varyans oranı: medyan {:.1f}, min {:.1f}, maks {:.1f}".format(
        e.varyans_orani.median(), e.varyans_orani.min(), e.varyans_orani.max()))
    print("Anlamlı (GA 0'ı dışlar): eşleştirilmiş {} / bağımsız {}  (etkili {} karşılaştırmada)".format(
        int(e.es_anlamli.sum()), int(e.bg_anlamli.sum()), len(e)))
    k = e[e.es_anlamli & ~e.bg_anlamli]
    print("Yalnız eşleştirilmiş tasarımda anlamlı:\n", k[["strateji", "durum", "delta_HC", "es_alt", "es_ust",
                                                           "bg_alt", "bg_ust"]].to_string(index=False))


if __name__ == "__main__":
    main()
