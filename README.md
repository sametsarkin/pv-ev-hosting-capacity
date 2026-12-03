# Joint PV–EV hosting capacity of a residential LV feeder (Türkiye)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24780764.svg)](https://doi.org/10.5281/zenodo.24780764)

Simulation code and results for the article

> A. S. Sarkın, *Joint hosting capacity of rooftop photovoltaics and electric vehicle charging in
> residential low-voltage networks: A probabilistic assessment and paired comparison of mitigation
> strategies* (under review).

The study adapts the IEEE European LV test feeder (55 single-phase households) to the Turkish
230/400 V base, models rooftop PV with PVGIS-SARAH3 irradiance for Ankara and home EV charging with a
Monte Carlo behaviour model, and computes the probabilistic hosting capacity (HC) with 15-min
quasi-static time-series (QSTS) power flows in OpenDSS. Nine mitigation strategies (smart charging,
Volt-VAR, Volt-Watt, source voltage, three battery control rules and a combined strategy) are
compared on a common set of scenarios (common random numbers). About 880,000 daily scenarios are
solved in total.

## Requirements

- Python 3.12
- Packages in `requirements.txt` (OpenDSS is included in `opendssdirect.py`; no separate installation)

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip install -r requirements.txt
python src/00_sebeke_indir.py                       # downloads the IEEE test feeders (first run only)
```

## Scripts (run in numerical order)

| Script | Purpose | Main output |
|---|---|---|
| `00_sebeke_indir.py` | Download IEEE 13-node and IEEE European LV feeders (OpenDSS files) | `data/networks/` |
| `01_ieee13_dogrulama.py` | Model validation on the IEEE 13-node feeder | `results/ieee13_*.csv` |
| `02_avrupa_ag_temel_senaryo.py` | Base-case QSTS of the LV feeder | `results/temel_senaryo_*.csv` |
| `03_pv_ev_profilleri.py` | PV (PVGIS) and EV profiles | `data/pv/`, `results/pv_*.csv`, `results/ev_ozet.csv` |
| `04_olasiliksal_hc.py` | Coarse probabilistic HC on a PV × EV grid | `results/hc_*.csv` |
| `05_ince_hc.py` | Fine HC with bootstrap confidence intervals | `results/hc_ince_*.csv` |
| `06_azaltim_stratejileri.py` | Nine mitigation strategies | `results/azaltim/`, `results/azaltim_ozet.csv` |
| `07_duyarlilik.py` | Sensitivity analysis (28 experiments) | `results/duyarlilik/`, `results/duyarlilik_ozet.csv` |
| `08_yayin_sekilleri.py` | Publication figures (TR / EN) | `results/sekiller/` |
| `09_dengesizlik.py` | Voltage unbalance (VUF ≤ 2 %) criterion | `results/dengesizlik/`, `results/dengesizlik_ozet.csv` |
| `10_tekno_ekonomik.py` | Annual (365-day) curtailment and cost per added HC unit | `results/tekno_ekonomik/`, `results/tekno_ekonomik_ozet.csv` |
| `11_grafik_ozet.py` | Graphical abstract | `results/sekiller/` |
| `12_ortak_rastgele.py` | Value of common random numbers: paired vs independent bootstrap of HC gains (no new simulations) | `results/ortak_rastgele_ozet.csv` |

Helper modules: `hc_motor.py` (scenario generation, QSTS, violation check, HC estimation),
`ev_model.py`, `pv_profil.py`, `ortak.py`.

Run times on a 12-core desktop: scripts 05–07 and 09 take 15–75 min each; script 10 takes about
45 min. Long runs print progress and remaining time.

Variable names and comments are in Turkish. Key terms: *barındırma kapasitesi* = hosting capacity,
*azaltım* = mitigation, *duyarlılık* = sensitivity, *dengesizlik* = unbalance, *ihlal* = violation,
*kısma* = curtailment, *senaryo* = scenario, *tohum* = random seed.

## Data sources

- **Network:** IEEE PES Distribution System Analysis Subcommittee, *European Low Voltage Test
  Feeder*; downloaded by `00_sebeke_indir.py` from the
  [dss-extensions/electricdss-tst](https://github.com/dss-extensions/electricdss-tst) mirror and not
  redistributed here.
- **PV:** European Commission JRC, PVGIS v5.3 (PVGIS-SARAH3), Ankara, 2023. `data/pv/` contains the
  hourly series downloaded through the PVGIS API and the derived 1-min representative days
  (© European Union; reuse authorised with acknowledgement of the source).
- **EV and cost parameters:** see the article (Section 2 and Table 10).

## Results

`results/` holds the raw scenario-level outputs (CSV), the summary tables used in the article and
all figures in Turkish (`sekiller/tr`) and English (`sekiller/en`).

## License

Code: MIT License (see `LICENSE`). Result files: CC BY 4.0.

## Citation

Please cite the article above. The code and results are archived on Zenodo:

> A. S. Sarkın, *pv-ev-hosting-capacity: Simulation code and results for the joint PV–EV hosting
> capacity of a residential LV feeder (Türkiye)*, Zenodo, 2026.
> https://doi.org/10.5281/zenodo.24780764
