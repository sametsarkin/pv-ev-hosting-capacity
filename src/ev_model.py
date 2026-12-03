"""Olasılıksal (Monte Carlo) konut tipi EV şarj modeli.

Her araç için eve varış saati, ertesi sabah ayrılış saati, günlük yol mesafesi, batarya
kapasitesi ve şarj cihazı gücü örneklenir; buradan şebekeden çekilen 1 dakikalık güç
profili (1440 nokta, gece yarısını aşan şarj başa sarılır) üretilir.

Parametre kaynakları KAYNAKLAR.md içindedir ([E1]–[E8]). Varış/ayrılış saatleri ve şarj
cihazı güç dağılımı hâlâ VARSAYIM'dır; duyarlılık analizinde taranmalıdır.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EVParametreleri:
    varis_ort_saat: float = 18.0        # eve varış, normal – VARSAYIM ([E1],[E2] akşam tepesini destekler)
    varis_std_saat: float = 1.5
    ayrilis_ort_saat: float = 7.5       # ertesi sabah ayrılış, normal – VARSAYIM
    ayrilis_std_saat: float = 1.0
    mesafe_medyan_km: float = 32.0      # log-normal; ortalama ≈ 38 km/gün = 13 859 km/yıl (TÜİK 2024) [E3]
    mesafe_sigma: float = 0.6           # yayılım – VARSAYIM
    tuketim_kwh_km: float = 0.19        # EV Database gerçek kullanım ort. 191 Wh/km [E4]; Weiss 2024 [E5]
    sarj_verimi: float = 0.88           # AC şarj kayıpları %12–20 [E6],[E7]
    maks_doluluk_orani: float = 0.80    # bir gecede eklenebilecek en fazla enerji / batarya
    batarya_kwh: tuple = (50.0, 60.0, 77.0, 85.0)   # Togg T10X SR/LR, Tesla Model Y RWD/LR kullanılabilir [E4],[E8]
    batarya_olasilik: tuple = (0.25, 0.25, 0.25, 0.25)
    sarj_gucu_kw: tuple = (3.7, 7.4)    # tek faz 16 A / 32 A – pay dağılımı VARSAYIM
    sarj_gucu_olasilik: tuple = (0.4, 0.6)
    ekstra: dict = field(default_factory=dict)


def ornekle(n: int, p: EVParametreleri = EVParametreleri(), rng=None) -> dict[str, np.ndarray]:
    """n araç için rastgele davranış örnekleri."""
    rng = np.random.default_rng(rng)
    varis = np.clip(rng.normal(p.varis_ort_saat, p.varis_std_saat, n), 12, 23.98)
    ayrilis = np.clip(rng.normal(p.ayrilis_ort_saat, p.ayrilis_std_saat, n), 4, 11)
    mesafe = rng.lognormal(np.log(p.mesafe_medyan_km), p.mesafe_sigma, n)
    batarya = rng.choice(p.batarya_kwh, n, p=p.batarya_olasilik)
    guc = rng.choice(p.sarj_gucu_kw, n, p=p.sarj_gucu_olasilik)
    enerji_batarya = np.minimum(mesafe * p.tuketim_kwh_km, p.maks_doluluk_orani * batarya)
    enerji_sebeke = enerji_batarya / p.sarj_verimi
    return dict(varis_saat=varis, ayrilis_saat=ayrilis, mesafe_km=mesafe, batarya_kwh=batarya,
                guc_kw=guc, enerji_sebeke_kwh=enerji_sebeke)


def yayilmis_profil(ornek: dict[str, np.ndarray]) -> np.ndarray:
    """Akıllı (yayılmış) şarj: gereken enerji tüm park süresine en düşük sabit güçle yayılır.

    Güç = min(cihaz gücü, enerji / park süresi). Aynı enerji aynı zaman penceresinde verilir,
    yalnızca tepe güç düşer (yerel, iletişimsiz bir kontrol – ör. ayrılış saati girilen şarj cihazı).
    """
    n = len(ornek["guc_kw"])
    profil = np.zeros((n, 1440))
    bas = np.round(ornek["varis_saat"] * 60).astype(int)
    park_dk = np.round((24 - ornek["varis_saat"] + ornek["ayrilis_saat"]) * 60).astype(int)
    guc = np.minimum(ornek["guc_kw"], ornek["enerji_sebeke_kwh"] / (park_dk / 60))
    sure_dk = np.minimum(np.ceil(ornek["enerji_sebeke_kwh"] / guc * 60).astype(int), park_dk)
    for i in range(n):
        idx = (bas[i] + np.arange(sure_dk[i])) % 1440
        profil[i, idx] = guc[i]
        fazla = sure_dk[i] * guc[i] / 60 - ornek["enerji_sebeke_kwh"][i]
        if fazla > 0 and sure_dk[i] > 0:
            profil[i, idx[-1]] -= fazla * 60
    return profil


def kontrolsuz_profil(ornek: dict[str, np.ndarray]) -> np.ndarray:
    """Kontrolsüz şarj: araç varır varmaz tam güçle şarj olur.

    Dönüş: (n, 1440) boyutlu [kW] dizisi. Şarj, ayrılış saatinde kesilir.
    """
    n = len(ornek["guc_kw"])
    profil = np.zeros((n, 1440))
    bas = np.round(ornek["varis_saat"] * 60).astype(int)
    park_dk = np.round((24 - ornek["varis_saat"] + ornek["ayrilis_saat"]) * 60).astype(int)
    sure_dk = np.ceil(ornek["enerji_sebeke_kwh"] / ornek["guc_kw"] * 60).astype(int)
    sure_dk = np.minimum(sure_dk, park_dk)
    for i in range(n):
        idx = (bas[i] + np.arange(sure_dk[i])) % 1440
        profil[i, idx] = ornek["guc_kw"][i]
        # Son dakikada fazla verilen enerjiyi düzelt (enerji korunumu)
        fazla = sure_dk[i] * ornek["guc_kw"][i] / 60 - ornek["enerji_sebeke_kwh"][i]
        if fazla > 0 and sure_dk[i] > 0:
            profil[i, idx[-1]] -= fazla * 60
    return profil
