# Does machine learning beat the price-to-rent ratio?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/margauxvangeyt/ptr-ml-germany-capstone/blob/main/capstone.ipynb)

AI for Finance capstone (IE Master in Finance, Prof. Josep Gisbert), Type B: replication and extension.

* **Part A, replication:** Vogt (2025, *Real Estate Management and Valuation* 33(3)) on the Jordà–Schularick–Taylor Macrohistory database (18 countries, 1870–2020; 16 have complete features), reported on two targets side by side: the paper's raw PTR level (the headline R² does not reproduce) and my within-country standardised PTR (not in the paper), plus diagnostics: overfitting gap, residual pictures, structural break.
* **Part B, extension:** an ML regional allocation signal for German housing (401 counties, AHS price and rent levels 2007–2025), evaluated net of German transaction costs against the simple high-rental-yield (PTR) rule, with volatility and Sharpe ratio (over 3-month Euribor) for every signal, and diagnostics: depth validation curve, permutation importance, grouped Shapley values.
* **Part C:** a pre-declared, fully reported search for an ML edge on ~8,200 postcodes (22 variants × 2 portfolio rules).
* **Part D:** robustness checks: operating costs, index noise, regimes, cost multipliers, block-bootstrap confidence intervals, and k-means market types chosen with the elbow, silhouette and scree checks from Session 4 (the rule re-tested within each type).

## Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute capstone.ipynb   # or: click the Colab badge above, Runtime → Run all
```

In Colab, the first cell clones this repository so the notebook finds `data/` and `results/`. A full run from scratch took about 12 minutes on a 2-core cloud machine; free Google Colab is slower. About 5 of those minutes are the Part A replication (2 targets x 20 country splits x 4 models). By default (`FAST = True` in the setup cell, section 0) the notebook loads those splits from `results/A1_splits_ptr_z.csv` and `results/A1_splits_ptr_raw.csv` instead of refitting them, which gives identical numbers (verified) in about 7 minutes on the same machine. Set `FAST = False` to refit the replication from scratch; it prints its progress after every split. Either way, the notebook downloads all data from the original sources into `data/`, prints SHA-256 checksums, and writes every table to `results/` and every figure to `figures/`. Seeds are fixed (`SEED = 42`). Tree ensembles fit slightly differently across scikit-learn releases, so the setup cell installs scikit-learn 1.9.1 (the version behind the reported results) if another version is present.

| Data | Source | Notes |
|---|---|---|
| JST Macrohistory R6 | macrohistory.net (`JSTdatasetR6.xlsx`) | Downloaded at run time. `data/jst_r6_vogt.csv` holds all 2,718 rows of the same R6 file (sha256 c1bb91fe…) restricted to the columns used, as a fallback if the site is unreachable; both paths give the same results. Cite Jordà, Schularick & Taylor (2017). |
| AHS indices, 2026 edition | github.com/Ahlfeldt/AHS2023-toolkit (`APPLICATIONS/DATA/OUTPUT/2026`) | County and postcode price (EUR/m²) and rent (EUR/m²/month) levels. Cite Ahlfeldt, Heblich & Seidel (2023), RSUE 98. |
| Postcode covariates | same repository (`APPLICATIONS/DATA/INPUT`) | Income 2005/06, distance to CBD, settlement type, NDVI, tree cover, photo density. |

## Design choices that matter

* **No look-ahead:** a signal formed with year-*t* data earns the return of year *t*+2 (one-year publication lag). Walk-forward training only uses targets realised by the decision date (an embargo of horizon + lag years). Section B.2 shows that ignoring the lag more than doubles the rank IC and fakes a profit.
* **Costs:** buy side = state transfer tax (3.5–6.5%) + notary 2% + agent 3.57%; sell side 1%.
* **Multiple testing:** every Part C variant is reported in `results/C1_ml_search.csv`, with the round in which it was added.
* **Holding buffer:** the 40% buffer was fixed before any backtest; `results/D4_buffer_sensitivity.csv` reports every county signal with no buffer and 30%, 40% and 50% buffers.

## Course material used

Session 2 lab (pipelines, regularised linear models, ensembles) · Session 3 NYC lab (benchmarks, validation curve, chronological model selection, permutation importance, partial dependence, grouped Shapley values) · Session 4 lab (k-means, elbow, silhouette, PCA) · Session 5 lecture (look-ahead bias, embargo, backtest overfitting) · Session 12 lab (residual diagnostics, structural breaks, walk-forward test, benchmarks first, train/validation/test).

## Files

`capstone.ipynb` (the whole analysis) · `make_final.py` (generates the notebook from source) · `results/*.csv` (all tables) · `figures/*.png` (all figures) · `data/jst_r6_vogt.csv` (JST fallback subset).
