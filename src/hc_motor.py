"""Barındırma kapasitesi (HC) simülasyon motoru – IEEE Avrupa AG şebekesi.

Her senaryo: belirli PV ve EV penetrasyonunda, rastgele seçilmiş konutlara PV/EV atanır ve
bir gün 15 dakikalık adımlarla (96 adım, snapshot güç akışı) çözülür. Her adımda gerilim,
hat ve trafo yüklenmesi kaydedilir; senaryo sonunda ihlal bayrakları döndürülür.

Ortak rastgele sayılar (common random numbers): bir tohum için konutlar tek bir rastgele
sırada dizilir; %p penetrasyonda bu sıranın ilk round(p*N) konutu seçilir. Böylece aynı
tohumda penetrasyon arttıkça PV/EV kümeleri iç içe büyür ve HC eğrileri tutarlı olur.
Stratejiler (Aşama 6) aynı tohumları kullanır; farklar yalnızca stratejiden kaynaklanır.

Azaltım stratejileri (Ayarlar):
  sarj            "kontrolsuz" | "yayilmis"            (akıllı şarj)
  pv_kontrol      "yok" | "voltvar" | "voltvar_voltwatt" (IEEE 1547-2018 Kategori B)
  kaynak_pu       MV kaynak / trafo çıkış gerilimi (test şebekesi: 1.05)
  batarya_kwh/kw  PV'li konutlarda öz tüketim bataryası (0 = yok)
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import opendssdirect as dss
import pandas as pd

from ev_model import EVParametreleri, kontrolsuz_profil, ornekle, yayilmis_profil
from ortak import AGLAR, VERI, avrupa_ag_yukle

ADIM_DK = 15
N_ADIM = 1440 // ADIM_DK
DT_SAAT = ADIM_DK / 60

# Kablo tiplerine atanan sürekli akım taşıma kapasiteleri [A]. Test şebekesi bu değerleri
# içermez (Rivera & Jacobsen, arXiv:1706.10074). Kesitler LineCode R1 değerlerinden
# çıkarılmış ve katalog iletken dirençleriyle doğrulanmıştır. Ayrıntı: KAYNAKLAR.md [K1]–[K5].
NORMAMPS = {
    "4c_185": 355,         # 185 mm² Al Waveform, toprakta – Prysmian BS 7870-3.40 [K2], INA [K3]
    "4c_95_sac_xc": 245,   # 95 mm² Al Waveform, toprakta – [K2], [K3]
    "4c_70": 210,          # 70 mm² Al Waveform, toprakta – ELEK (IEC 60287) [K4]
    "35_sac_xsc": 130,     # 35 mm² Al split concentric servis – Eland 147 A (havada) [K5], ihtiyatlı
    "2c_16": 100,          # 16 mm² Cu concentric servis – Eland [K5]
    "2c_.0225": 90,        # ~14,5 mm² Cu servis – 16 mm² değerinden kesitle ölçeklendi (VEKİL)
    "2c_.007": 45,         # ~4,5 mm² Cu servis – Eland 4 mm² = 42 A (VEKİL)
    "4c_.35": 390,         # 0.35 in² Cu PILC – DOĞRULANAMADI (DNO tablosu gerekli)
    "4c_.1": 210,          # 0.1 in² Cu PILC – DOĞRULANAMADI
    "4c_.06": 160,         # 0.06 in² Cu PILC – DOĞRULANAMADI
}

# IEEE 1547-2018 Kategori B varsayılan eğrileri
VOLTVAR_V = (0.50, 0.92, 0.98, 1.02, 1.08, 1.50)
VOLTVAR_Q = (1.0, 1.0, 0.0, 0.0, -1.0, -1.0)      # kvarMax'a göre pu (kvarMax = 0.44 × kVA)
VOLTWATT_V = (0.50, 1.06, 1.10, 1.50)
VOLTWATT_P = (1.0, 1.0, 0.2, 0.2)                 # Pmpp'ye göre pu
INVERTER_KVA_ORANI = 1.1                          # kVA / kWp (tam güçte 0.44 pu Q için pay)


@dataclass
class Ayarlar:
    gun: str = "ilkbahar_acik"          # data/pv/ankara_temsili_gunler_1dk.csv sütunu
    trafo_kva: float = 800.0
    v_alt: float = 0.90
    v_ust: float = 1.10
    vuf_ust: float = 2.0                # gerilim dengesizlik faktörü sınırı [%] (EN 50160)
    pv_kwp_secenek: tuple = (3.0, 4.0, 5.0)
    pv_kwp_olasilik: tuple = (0.3, 0.4, 0.3)
    yuk_pf: float = 0.95
    # --- azaltım stratejileri ---
    sarj: str = "kontrolsuz"
    pv_kontrol: str = "yok"
    kaynak_pu: float = 1.05
    batarya_kwh: float = 0.0
    batarya_kw: float = 0.0
    batarya_verim: float = 0.90         # gidiş-dönüş
    batarya_min_soc: float = 0.10
    # "oz_tuketim"     : açgözlü – her PV fazlasıyla şarj (öğleden önce dolar)
    # "tepe_tahminli"  : gün öncesi kusursuz tahminle eşik; yalnızca fazlanın eşiği aşan kısmı
    #                    şarj edilir, eşik bataryayı tam dolduracak şekilde seçilir (üst sınır)
    # "ihracat_siniri" : tahminsiz kural – şebekeye verilen güç batarya_ihracat_orani × kWp ile
    #                    sınırlanır, aşan kısım bataryaya
    batarya_mod: str = "oz_tuketim"
    batarya_ihracat_orani: float = 0.5


_A = np.exp(2j * np.pi / 3)


def vuf_maks(re_im: np.ndarray, uc_faz: np.ndarray) -> float:
    """Üç fazlı baralarda en büyük gerilim dengesizlik faktörü VUF = |V2|/|V1| [%].

    Faz-nötr fazörlerinden simetrili bileşenler; sıfır bileşen VUF'yi etkilemez.
    """
    v = re_im[0::2] + 1j * re_im[1::2]
    va, vb, vc = v[uc_faz[:, 0]], v[uc_faz[:, 1]], v[uc_faz[:, 2]]
    v1 = va + _A * vb + _A ** 2 * vc
    v2 = va + _A ** 2 * vb + _A * vc
    return float(100 * (np.abs(v2) / np.abs(v1)).max())


def _ortalama15(x: np.ndarray) -> np.ndarray:
    return x.reshape(*x.shape[:-1], N_ADIM, ADIM_DK).mean(-1)


def iter_lines():
    i = dss.Lines.First()
    while i > 0:
        yield i
        i = dss.Lines.Next()


class Sebeke:
    """Bir süreçte bir kez derlenen ve senaryolar arasında yeniden kullanılan şebeke."""

    def __init__(self, ayar: Ayarlar = Ayarlar()):
        self.ayar = ayar
        avrupa_ag_yukle(dss, ayar.kaynak_pu)
        dss.Text.Command(f"Transformer.TR1.kVAs=[{ayar.trafo_kva} {ayar.trafo_kva}]")
        for _ in iter_lines():
            dss.Lines.NormAmps(NORMAMPS[dss.Lines.LineCode().lower()])
        # Konutlar: yük adı, bağlı düğüm, 15 dk temel profil
        klasor = AGLAR / "EuropeanLV"
        sekil_dosya = dict(re.findall(r"Loadshape\.(\S+).*?file=(\S+?)\)",
                                      (klasor / "LoadShapes.txt").read_text()))
        self.yuklar, self.dugumler, profiller = [], [], []
        for satir in (klasor / "Loads.txt").read_text().splitlines():
            m = re.search(r"Load\.(\S+).*Bus1=(\S+).*Yearly=(\S+)", satir)
            if m:
                self.yuklar.append(m.group(1))
                self.dugumler.append(m.group(2))
                profiller.append(np.loadtxt(klasor / sekil_dosya[m.group(3)]))
        self.n = len(self.yuklar)
        self.temel = _ortalama15(np.array(profiller))                       # (n, 96) kW
        self.tan_phi = np.tan(np.arccos(ayar.yuk_pf))
        # Her konuta tek fazlı PVSystem (senaryoda boyutlandırılır; PV'siz konutta ihmal edilebilir)
        for i, d in enumerate(self.dugumler):
            dss.Text.Command(f"New PVSystem.PV{i} Phases=1 Bus1={d} kV=0.23 kVA=0.001 Pmpp=0.001 "
                             f"irradiance=0 pf=1 %cutin=0.01 %cutout=0.01 VarFollowInverter=yes "
                             f"kvarMax=0.00044 kvarMaxAbs=0.00044")
        if ayar.pv_kontrol != "yok":
            x, y = ",".join(map(str, VOLTVAR_V)), ",".join(map(str, VOLTVAR_Q))
            dss.Text.Command(f"New XYcurve.vv npts={len(VOLTVAR_V)} Xarray=[{x}] Yarray=[{y}]")
            ortak = ("vvc_curve1=vv RefReactivePower=VARMAX voltage_curvex_ref=rated "
                     "DeltaQ_factor=0.2 VarChangeTolerance=0.0005 VoltageChangeTolerance=0.0001 EventLog=no")
            if ayar.pv_kontrol == "voltvar":
                dss.Text.Command(f"New InvControl.ic Mode=VOLTVAR {ortak}")
            elif ayar.pv_kontrol == "voltvar_voltwatt":
                x, y = ",".join(map(str, VOLTWATT_V)), ",".join(map(str, VOLTWATT_P))
                dss.Text.Command(f"New XYcurve.vw npts={len(VOLTWATT_V)} Xarray=[{x}] Yarray=[{y}]")
                dss.Text.Command(f"New InvControl.ic CombiMode=VV_VW voltwatt_curve=vw "
                                 f"VoltwattYAxis=PMPPPU deltaP_factor=0.2 ActivePChangeTolerance=0.0005 {ortak}")
            else:
                raise ValueError(ayar.pv_kontrol)
        dss.Text.Command("Set Mode=Snapshot ControlMode=Static MaxControlIter=500")
        # İndeksler (isimle seçmekten hızlı)
        ad_yuk = [a.lower() for a in dss.Loads.AllNames()]
        self.yuk_idx = [ad_yuk.index(y.lower()) + 1 for y in self.yuklar]
        ad_pv = [a.lower() for a in dss.PVsystems.AllNames()]
        self.pv_idx = [ad_pv.index(f"pv{i}") + 1 for i in range(self.n)]
        pd_adlar = [a.lower() for a in dss.PDElements.AllNames()]
        self.hat_mask = np.array([a.startswith("line.") for a in pd_adlar])
        self.trafo_pos = pd_adlar.index("transformer.tr1")
        dugum_adlari = [n.lower() for n in dss.Circuit.AllNodeNames()]
        self.lv_mask = np.array([not n.startswith("sourcebus") for n in dugum_adlari])
        # Gerilim dengesizliği: üç fazı da bulunan AG baraları için (a, b, c) düğüm indeksleri
        konum = {n: i for i, n in enumerate(dugum_adlari)}
        baralar = {n.rsplit(".", 1)[0] for n in dugum_adlari if not n.startswith("sourcebus")}
        self.uc_faz = np.array([[konum[f"{b}.{f}"] for f in (1, 2, 3)] for b in sorted(baralar)
                                if all(f"{b}.{f}" in konum for f in (1, 2, 3))])
        self.pv_profil = _ortalama15(pd.read_csv(VERI / "pv" / "ankara_temsili_gunler_1dk.csv",
                                                 index_col=0)[ayar.gun].values)

    # ---------------------------------------------------------------------------------------
    def _sarj_esigi(self, fazla: np.ndarray) -> np.ndarray:
        """Her konut için eşik T: Σ min((fazla−T)+, P_bat)·Δt·η = kullanılabilir kapasite (ikiye bölme)."""
        a = self.ayar
        eta = np.sqrt(a.batarya_verim)
        hedef = (1 - a.batarya_min_soc) * a.batarya_kwh
        alt = np.zeros(self.n)
        ust = np.clip(fazla.max(1), 0, None)
        for _ in range(40):
            orta = (alt + ust) / 2
            enerji = np.minimum(np.clip(fazla - orta[:, None], 0, None), a.batarya_kw).sum(1) * DT_SAAT * eta
            yeterli = enerji >= hedef
            alt = np.where(yeterli, orta, alt)   # eşik yükseltilebilir
            ust = np.where(yeterli, ust, orta)
        return alt  # fazla yetersizse 0 → öz tüketimle aynı

    def _batarya(self, pv_kw: np.ndarray, talep_kw: np.ndarray, var: np.ndarray,
                 kwp: np.ndarray | None = None) -> np.ndarray:
        """Konut bataryası: PV fazlasıyla şarj, açıkta deşarj (şebekeye deşarj yok).

        Şarj kuralı `ayar.batarya_mod`a göre. Tepe kesen modlarda deşarj, bataryanın PV
        tepesini karşılamaya ayrılan enerjisini sabahki açıklara harcamasın diye yalnızca
        PV tepesinden (öğle) sonra serbesttir.
        Dönüş: (n, 96) batarya gücü, + şarj / − deşarj [kW].
        """
        a = self.ayar
        eta = np.sqrt(a.batarya_verim)
        e_min, e_max = a.batarya_min_soc * a.batarya_kwh, a.batarya_kwh
        e = np.full(self.n, e_min)
        p = np.zeros_like(pv_kw)
        fazla_tum = pv_kw - talep_kw
        if a.batarya_mod == "oz_tuketim":
            esik = np.zeros(self.n)
        elif a.batarya_mod == "tepe_tahminli":
            esik = self._sarj_esigi(fazla_tum)
        elif a.batarya_mod == "ihracat_siniri":
            esik = a.batarya_ihracat_orani * kwp
        else:
            raise ValueError(a.batarya_mod)
        t_tepe = int(np.argmax(self.pv_profil)) if a.batarya_mod != "oz_tuketim" else 0
        for t in range(N_ADIM):
            fazla = fazla_tum[:, t]
            sarj = np.minimum.reduce([np.clip(fazla - esik, 0, None), np.full(self.n, a.batarya_kw),
                                      (e_max - e) / DT_SAAT / eta])
            desarj = np.minimum.reduce([np.clip(-fazla, 0, None), np.full(self.n, a.batarya_kw),
                                        (e - e_min) * eta / DT_SAAT])
            if t < t_tepe:
                desarj = np.zeros(self.n)
            sarj, desarj = sarj * var, desarj * var
            e = e + sarj * DT_SAAT * eta - desarj * DT_SAAT / eta
            p[:, t] = sarj - desarj
        return p

    def senaryo(self, pv_oran: float, ev_oran: float, tohum: int,
                ev_param: EVParametreleri = EVParametreleri()) -> dict:
        a = self.ayar
        rng = np.random.default_rng(tohum)
        sira_pv = rng.permutation(self.n)
        sira_ev = rng.permutation(self.n)
        kwp = rng.choice(a.pv_kwp_secenek, self.n, p=a.pv_kwp_olasilik)
        ornek = ornekle(self.n, ev_param, rng)
        profil = yayilmis_profil if a.sarj == "yayilmis" else kontrolsuz_profil
        ev_tum = _ortalama15(profil(ornek))                                  # (n, 96)

        pv_var = np.zeros(self.n, bool)
        pv_var[sira_pv[:round(pv_oran * self.n)]] = True
        ev_var = np.zeros(self.n, bool)
        ev_var[sira_ev[:round(ev_oran * self.n)]] = True
        pmpp = np.where(pv_var, kwp, 0.001)
        pv_kw = np.where(pv_var, kwp, 0.0)[:, None] * self.pv_profil[None, :]  # kullanılabilir PV
        ev_kw = np.where(ev_var[:, None], ev_tum, 0.0)
        talep = self.temel + ev_kw
        bat = (self._batarya(pv_kw, talep, pv_var, kwp) if a.batarya_kwh > 0 else np.zeros_like(talep))
        yuk_kw = talep + bat
        yuk_kvar = self.temel * self.tan_phi

        for i in range(self.n):
            dss.PVsystems.Idx(self.pv_idx[i])
            dss.PVsystems.Pmpp(pmpp[i])
            dss.PVsystems.kVARated(pmpp[i] * INVERTER_KVA_ORANI)
            dss.Text.Command(f"PVSystem.PV{i}.kvarMax={0.44 * pmpp[i] * INVERTER_KVA_ORANI} "
                             f"kvarMaxAbs={0.44 * pmpp[i] * INVERTER_KVA_ORANI}")

        vmax = np.empty(N_ADIM); vmin = np.empty(N_ADIM)
        hat = np.empty(N_ADIM); trafo = np.empty(N_ADIM); vuf = np.empty(N_ADIM)
        pv_gercek = np.zeros(N_ADIM)
        yakinsamayan = 0
        for t in range(N_ADIM):
            for i in range(self.n):
                dss.Loads.Idx(self.yuk_idx[i])
                dss.Loads.kW(yuk_kw[i, t])
                dss.Loads.kvar(yuk_kvar[i, t])
                dss.PVsystems.Idx(self.pv_idx[i])
                dss.PVsystems.Irradiance(self.pv_profil[t] if pv_var[i] else 0.0)
            dss.Solution.Solve()
            yakinsamayan += int(not dss.Solution.Converged())
            v = np.asarray(dss.Circuit.AllBusMagPu())[self.lv_mask]
            yuk = np.asarray(dss.PDElements.AllPctNorm())
            vmax[t], vmin[t] = v.max(), v.min()
            hat[t] = yuk[self.hat_mask].max()
            trafo[t] = yuk[self.trafo_pos]
            vuf[t] = vuf_maks(np.asarray(dss.Circuit.AllBusVolts()), self.uc_faz)
            if a.pv_kontrol == "voltvar_voltwatt" and self.pv_profil[t] > 0:
                for i in np.flatnonzero(pv_var):
                    dss.PVsystems.Idx(self.pv_idx[i])
                    pv_gercek[t] += dss.PVsystems.kW()
            else:
                pv_gercek[t] = pv_kw[:, t].sum()

        pv_enerji = pv_kw.sum() * DT_SAAT
        return dict(pv_oran=pv_oran, ev_oran=ev_oran, tohum=tohum,
                    vmax=vmax.max(), vmin=vmin.min(), hat_maks=hat.max(), trafo_maks=trafo.max(),
                    asiri_gerilim=bool(vmax.max() > a.v_ust), dusuk_gerilim=bool(vmin.min() < a.v_alt),
                    hat_asiri=bool(hat.max() > 100), trafo_asiri=bool(trafo.max() > 100),
                    vuf_maks=vuf.max(), dengesizlik=bool(vuf.max() > a.vuf_ust),
                    pv_kwp_toplam=float(np.where(pv_var, kwp, 0).sum()), ev_sayisi=int(ev_var.sum()),
                    pv_enerji_kwh=pv_enerji,
                    kisilan_enerji_kwh=pv_enerji - pv_gercek.sum() * DT_SAAT,
                    yakinsamayan_adim=yakinsamayan)


# --- çoklu süreç yardımcıları -------------------------------------------------------------
_SEBEKE: Sebeke | None = None


def isci_baslat(ayar_sozluk: dict) -> None:
    global _SEBEKE
    _SEBEKE = Sebeke(Ayarlar(**ayar_sozluk))


def isci_calistir(gorev: tuple) -> dict:
    return _SEBEKE.senaryo(*gorev)


def ayar_sozluk(ayar: Ayarlar) -> dict:
    return asdict(ayar)


def paralel_kos(gorevler: list, ayar: Ayarlar, surec: int = 12, chunksize: int = 50) -> list:
    """Senaryoları paralel çözer; ~%5'te bir ilerleme ve tahmini kalan süre yazdırır."""
    import time
    from multiprocessing import Pool

    n, sonuc, t0, sonraki = len(gorevler), [], time.time(), 0.05
    with Pool(surec, initializer=isci_baslat, initargs=(ayar_sozluk(ayar),)) as havuz:
        for r in havuz.imap(isci_calistir, gorevler, chunksize=chunksize):
            sonuc.append(r)
            oran = len(sonuc) / n
            if oran >= sonraki or len(sonuc) == n:
                gecen = time.time() - t0
                print(f"  %{oran * 100:5.1f}  {len(sonuc)}/{n}  geçen {gecen / 60:4.1f} dk  "
                      f"kalan ~{gecen / oran * (1 - oran) / 60:4.1f} dk", flush=True)
                sonraki += 0.05
    print(f"{n} senaryo {time.time() - t0:.0f} s", flush=True)
    return sonuc
