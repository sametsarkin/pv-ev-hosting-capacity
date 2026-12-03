"""Proje genelinde kullanılan yollar ve yardımcı fonksiyonlar."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJE = Path(__file__).resolve().parents[1]
VERI = PROJE / "data"
AGLAR = VERI / "networks"
SONUC = PROJE / "results"
SONUC.mkdir(exist_ok=True)

IEEE13_DSS = AGLAR / "IEEE13" / "IEEE13Nodeckt.dss"
AVRUPA_AG_DSS = AGLAR / "EuropeanLV" / "Master.dss"


def dss_yukle(dss, dosya: Path) -> None:
    """Bir .dss dosyasını, göreli yollar çalışsın diye kendi klasöründen derler."""
    dss.Basic.ClearAll()
    dss.Text.Command(f'Compile "{dosya}"')


def avrupa_ag_yukle(dss, kaynak_pu: float = 1.05) -> None:
    """IEEE Avrupa AG şebekesini Türkiye gerilim tabanına uyarlayarak yükler.

    Özgün dosya İngiltere tabanındadır (trafo 11/0,416 kV → 240 V faz-nötr). Türkiye'de AG
    nominali 230/400 V'tur (TS EN 50160, EPDK). Trafo sekonderi 0,4 kV'a, gerilim tabanı
    0,4 kV'a (230,9 V faz-nötr) çekilir; böylece pu değerleri ve inverter eğrileri 230 V'a
    göredir. kaynak_pu, boşta AG gerilimini doğrudan belirler (1,05 → ~242 V).
    """
    dss_yukle(dss, AVRUPA_AG_DSS)
    dss.Text.Command("Transformer.TR1.kVs=[11 0.4]")
    dss.Text.Command(f"Vsource.Source.pu={kaynak_pu}")
    dss.Text.Command("Set VoltageBases=[11 0.4]")
    dss.Text.Command("CalcVoltageBases")
