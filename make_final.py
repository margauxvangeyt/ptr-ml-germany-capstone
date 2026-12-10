"""Builds the final capstone notebook. Run: python make_final.py capstone.ipynb"""
import sys
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Does machine learning beat the price-to-rent ratio?
### Replicating Vogt (2025) and testing an ML allocation signal across German housing markets, 2007–2025

**AI for Finance · Final capstone (Type B: replication and extension) · Margaux · IE Master in Finance**

| Part | Question | Data |
|---|---|---|
| A. Replication | Can boosted trees explain price-to-rent (PTR) ratios out of sample, as Vogt (2025) reports? | Jordà–Schularick–Taylor Macrohistory R6: 18 countries, 1870–2020 |
| B. Extension | Can an ML model pick German regions that beat the housing market **after transaction costs**, and beat the simple "buy high rental yield" rule? | AHS hedonic price and rent levels (Ahlfeldt, Heblich & Seidel, 2023): 401 counties and ~8,200 postcodes, 2007–2025 |
| C. ML search | Pre-declared, fully reported search for an ML edge (covariates, losses, value-trap veto, turnover control, structured forecasts) | Postcodes |
| D. Robustness | Operating costs, regimes, index noise, bootstrap confidence intervals | Counties |

**Running this notebook.** Run all cells top to bottom (about 7 minutes with the default `FAST = True`, about 12 minutes from scratch with `FAST = False`, measured on a 2-core machine; free Colab is slower). Every table and figure in the manuscript is produced here. Data are downloaded from the original sources and cached in `data/`; file checksums are printed so the exact vintage is documented.
""")

md("## 0. Setup and declared design parameters")
code(r"""
# Colab / fresh-folder setup: if the repository files are not next to this notebook
# (for example when it is opened in Google Colab straight from GitHub), clone the public
# repository and run inside it, so data/, results/ and figures/ are found.
import os, subprocess
from pathlib import Path
REPO_URL = "https://github.com/margauxvangeyt/ptr-ml-germany-capstone.git"
if not Path("data/jst_r6_vogt.csv").exists():
    if not Path("ptr-ml-germany-capstone/data").exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
    os.chdir("ptr-ml-germany-capstone")
print("Working directory:", os.getcwd())
""")
code(r"""
import subprocess, sys, importlib.util, importlib.metadata
for pkg in ["shap", "openpyxl"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
# Tree ensembles give slightly different fits across scikit-learn releases; the reported results use 1.9.1.
SKLEARN = "1.9.1"
if importlib.metadata.version("scikit-learn") != SKLEARN:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"scikit-learn=={SKLEARN}"])

import hashlib, time, warnings
from pathlib import Path
from urllib.request import urlopen, Request
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import r2_score
import shap

warnings.filterwarnings("ignore")
SEED = 42
# FAST = True (default) loads the cached replication splits in results/ (A1_splits_*.csv) instead of refitting
# 2 x 20 country splits x 4 models, the slowest step (about 5 of the 12 minutes of a full run on a 2-core machine). Numbers are identical.
# Set FAST = False to refit the replication from scratch (progress is printed after every split).
FAST = True
FIG, DATA, OUT = Path("figures"), Path("data"), Path("results")
for p in (FIG, DATA, OUT): p.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
NAVY, ORANGE, GREY, RED = "#102b46", "#e07a1f", "#8a8a8a", "#b33"
pd.set_option("display.width", 200)

# ---- Part B/C/D design: fixed before looking at any test result ----
LAG = 1              # a year-t index is only available after year t: trade from t+1, earn the return of t+2
OPEX = 0.25          # share of gross rent lost to maintenance, vacancy and management
TOP_Q = 0.20         # hold the top 20% of regions by signal, equally weighted
BUFFER = 0.40        # turnover control: keep a holding while it ranks in the top 40%
FIRST_TEST = 2012    # earliest signal year evaluated out of sample
EVAL_FROM = 2017     # common evaluation window for all Part C variants (needs 3-year targets)
# German transaction costs (% of value). Transfer tax (Grunderwerbsteuer) by state, current rates.
TRANSFER_TAX = {"01": 6.5, "02": 5.5, "03": 5.0, "04": 5.0, "05": 6.5, "06": 6.0, "07": 5.0, "08": 5.0,
                "09": 3.5, "10": 6.5, "11": 6.0, "12": 6.5, "13": 6.0, "14": 5.5, "15": 5.0, "16": 5.0}
NOTARY, AGENT, SELL_SIDE, AVG_TAX = 2.0, 3.57, 1.0, 5.5

def download(url, path):
    path = DATA / path
    if not path.exists():
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 (research notebook)"})
        path.write_bytes(urlopen(req, timeout=120).read())
    print(f"{path.name}: {path.stat().st_size/1e6:.1f} MB, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]}")
    return path

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", dpi=160); plt.show()
""")

# ------------------------------------------------------------------ PART A
md(r"""
---
# Part A. Replication of Vogt (2025)

Vogt (2025, *Real Estate Management and Valuation* 33(3), 36–48) explains the price-to-rent ratio of 18 advanced economies since 1870 with boosted regression trees and interprets the model with partial dependence and Shapley values. Reported results: boosted trees out-of-sample R² **0.48** (in-sample 0.75), random forest 0.42, neural net 0.40, OLS 0.04. The test set is about 20% of observations, drawn as whole countries. **The paper's target is the raw PTR level**; only the features are standardised by country (the paper reports that dropping this feature standardisation gives an in-sample R² above 0.9 and an out-of-sample R² of about 0.3).

**Faithful elements:** same data (JST, which includes the rental yield, PTR = 1 / yield), the same feature families (5- and 20-year real price and rent growth, variance of Holt-detrended real house prices, rent and wage growth variances, dividend yield, real bill rate and its path), country-wise standardisation of features, removal of observations beyond 2.5 IQR from the median, scikit-learn gradient boosting with 1,000 trees, depth 3 and learning rate 0.01, a cross-validated grid, and a country-held-out test set.

**My change, reported separately:** I also standardise the *target* within each country (PTR as a z-score of the country's own history). This is not in the paper. Both versions are shown side by side below, and the diagnostics that follow use the within-country target.

**Choices the paper leaves open, made explicit here:** Holt smoothing parameters (α = 0.3, β = 0.1, one-sided recursion), 20-year rolling windows for "experienced" variances, and the dividend yield and bill rate taken directly from JST. Because a single random draw of test countries is fragile, the test is repeated over **20 random country splits**.
""")
code(r"""
JST_URL = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx"
try:
    jst = pd.read_excel(download(JST_URL, "JSTdatasetR6.xlsx"))
except Exception as e:  # fallback: all rows of the R6 file, restricted to the columns used (identical results)
    print(f"JST download unavailable ({type(e).__name__}): using the cached R6 subset data/jst_r6_vogt.csv")
    jst = pd.read_csv(DATA / "jst_r6_vogt.csv")
jst = jst.sort_values(["iso", "year"]).reset_index(drop=True)
print(jst.shape, "countries:", jst.iso.nunique(), "years:", jst.year.min(), "–", jst.year.max())
""")
code(r"""
j = jst.copy(); g = j.groupby("iso")
j["ptr"] = 1 / j.housing_rent_yd
j["infl"] = g.cpi.pct_change(fill_method=None)  # no gap filling: same result on pandas 2 and 3
j["rent_idx"] = j.housing_rent_yd * j.hpnom            # rent index implied by yield x price index
j["real_p"], j["real_r"], j["real_w"] = j.hpnom / j.cpi, j.rent_idx / j.cpi, j.wage / j.cpi
g = j.groupby("iso")
ann = lambda s, k: (s / s.shift(k)) ** (1 / k) - 1
for v, n in [("real_p", "p"), ("real_r", "r")]:
    for k in (5, 20):
        j[f"g_{n}{k}"] = g[v].transform(lambda s: ann(s, k))
j["dw"], j["dr"] = g.real_w.pct_change(fill_method=None), g.real_r.pct_change(fill_method=None)

def holt_resid(s, a=0.3, b=0.1):
    # one-sided Holt (double exponential) smoothing of log real prices; residual = surprise vs trend
    x = np.log(s.values); out = np.full(len(x), np.nan); L = T = None
    for i, v in enumerate(x):
        if np.isnan(v): continue
        if L is None: L, T = v, 0.0; continue
        f = L + T; out[i] = v - f; Ln = a * v + (1 - a) * f; T = b * (Ln - L) + (1 - b) * T; L = Ln
    return pd.Series(out, index=s.index)

j["p_dev"] = g.real_p.transform(holt_resid); g = j.groupby("iso")
roll_var = lambda s: s.rolling(20, min_periods=10).var()
j["var_p"], j["var_r"], j["var_w"] = g.p_dev.transform(roll_var), g.dr.transform(roll_var), g.dw.transform(roll_var)
j["real_bill"] = j.bill_rate - j.infl
j["d_bill5"] = j.bill_rate - g.bill_rate.shift(5)
VF = ["g_p20", "g_p5", "g_r20", "g_r5", "var_p", "var_r", "var_w", "eq_dp", "real_bill", "d_bill5"]
VLAB = {"g_p20": "Real price growth, 20y", "g_p5": "Real price growth, 5y", "g_r20": "Real rent growth, 20y",
        "g_r5": "Real rent growth, 5y", "var_p": "Variance detrended price", "var_r": "Variance rent growth",
        "var_w": "Variance wage growth", "eq_dp": "Dividend yield", "real_bill": "Real bill rate", "d_bill5": "Bill rate change, 5y"}

# descriptive: PTR distribution (paper Table 1: median 21.05, IQR 16.5–27.3)
ptr_desc = j.ptr.describe(percentiles=[.1, .25, .5, .75, .9]).rename("PTR (all country-years)")
display(ptr_desc.to_frame().T.round(2))

v = j.dropna(subset=VF + ["ptr"]).copy()
def within(s, k=2.5):
    q1, q3 = s.quantile([.25, .75]); return (s - s.median()).abs() <= k * (q3 - q1)
keep = np.logical_and.reduce([within(v[c]) for c in VF + ["ptr"]])
print(f"Complete cases {len(v)} -> after 2.5 IQR screen {keep.sum()} ({v[keep].iso.nunique()} countries)")
v = v[keep].copy()
for c in VF:
    v[c + "_z"] = v.groupby("iso")[c].transform(lambda s: (s - s.mean()) / s.std())
v["ptr_z"] = v.groupby("iso").ptr.transform(lambda s: (s - s.mean()) / s.std())
VZ = [c + "_z" for c in VF]
""")
code(r"""
def vogt_models():
    bt_grid = GridSearchCV(GradientBoostingRegressor(learning_rate=0.01, random_state=SEED),
                           {"n_estimators": [500, 1000], "max_depth": [2, 3]}, cv=GroupKFold(5), scoring="r2",
                           n_jobs=-1)  # parallel over grid points and folds: same fits, same numbers, faster
    return {"Boosted trees": bt_grid,
            "Random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
            "Neural net": MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000, early_stopping=True, random_state=SEED),
            "OLS": LinearRegression()}

def country_split_experiment(target, n_splits=20, n_test=4):
    rng = np.random.default_rng(SEED); countries = sorted(v.iso.unique()); rows = []; t0 = time.time()
    for k in range(n_splits):
        print(f"  {target}: split {k+1}/{n_splits}, {time.time()-t0:.0f}s elapsed", flush=True)
        test_c = rng.choice(countries, n_test, replace=False)
        tr, te = v[~v.iso.isin(test_c)], v[v.iso.isin(test_c)]
        for name, m in vogt_models().items():
            fit_kw = {"groups": tr.iso} if name == "Boosted trees" else {}
            m.fit(tr[VZ], tr[target], **fit_kw)
            rows.append({"split": k, "model": name, "IS": r2_score(tr[target], m.predict(tr[VZ])),
                         "OOS": r2_score(te[target], m.predict(te[VZ]))})
    return pd.DataFrame(rows)

cache_z, cache_raw = OUT / "A1_splits_ptr_z.csv", OUT / "A1_splits_ptr_raw.csv"
if FAST:  # fetch the cached splits from the public repository if they are not on disk
    for p in (cache_z, cache_raw):
        if not p.exists():
            try:
                p.write_bytes(urlopen("https://raw.githubusercontent.com/margauxvangeyt/ptr-ml-germany-capstone/main/results/" + p.name, timeout=60).read())
            except Exception as e:
                print(f"Could not fetch {p.name} ({type(e).__name__}): refitting instead")
if FAST and cache_z.exists() and cache_raw.exists():
    rep_z, rep_raw = pd.read_csv(cache_z), pd.read_csv(cache_raw)
    print("FAST mode: loaded the cached replication splits from results/")
else:
    t0 = time.time()
    rep_z = country_split_experiment("ptr_z")      # my variant: target standardised within country (not in the paper)
    rep_raw = country_split_experiment("ptr")      # the paper's target: raw PTR level
    rep_z.to_csv(cache_z, index=False); rep_raw.to_csv(cache_raw, index=False)
    print(f"Replication splits: {time.time()-t0:.0f}s")
paper = pd.Series({"Boosted trees": 0.48, "Random forest": 0.42, "Neural net": 0.40, "OLS": 0.04})
band = lambda r: r.groupby("model").OOS.apply(lambda s: f"{s.quantile(.05):.2f} to {s.quantile(.95):.2f}")
tabA = pd.DataFrame({
    "Paper OOS R² (raw PTR)": paper,
    "Raw PTR (paper's target): OOS R², median of 20 splits": rep_raw.groupby("model").OOS.median(),
    "Raw PTR: 5th–95th pct": band(rep_raw),
    "Raw PTR: in-sample R²": rep_raw.groupby("model").IS.median(),
    "Within-country PTR (my variant): OOS R², median": rep_z.groupby("model").OOS.median(),
    "Within-country: 5th–95th pct": band(rep_z),
    "Within-country: in-sample R²": rep_z.groupby("model").IS.median()}).loc[paper.index]
tabA.to_csv(OUT / "A1_replication.csv"); tabA.round(2)
""")
code(r"""
both = pd.concat([rep_raw.assign(Target="Raw PTR (paper's target)"), rep_z.assign(Target="Within-country PTR (my variant)")])
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=both, x="model", y="OOS", hue="Target", order=paper.index, palette=["#cfd8e3", "#8fa9c4"], ax=ax)
ax.scatter(range(4), paper.values, color=ORANGE, zorder=5, s=70, label="Vogt (2025), single split")
ax.axhline(0, color="k", lw=.8); ax.set(xlabel=None, ylabel="Out-of-sample R², held-out countries",
                                         title="Replication: OOS R² across 20 random country splits"); ax.legend(fontsize=8)
savefig("A1_replication_r2")
""")
code(r"""
# Interpretation on the full sample, mirroring the paper's Table 3 and Figs 4-7
bt_full = GradientBoostingRegressor(n_estimators=1000, max_depth=3, learning_rate=0.01, random_state=SEED).fit(v[VZ], v.ptr_z)
imp = pd.Series(bt_full.feature_importances_, index=[VLAB[c] for c in VF]).sort_values(ascending=False)
paper_imp = pd.Series({"Real price growth, 20y": .32, "Variance detrended price": .30, "Real rent growth, 20y": .09,
                       "Variance wage growth": .07, "Variance rent growth": .06, "Dividend yield": .05, "Real bill rate": .05})
display(pd.DataFrame({"Replication": imp, "Vogt (2025)": paper_imp}).round(2))
X_named = v[VZ].rename(columns={c + "_z": VLAB[c] for c in VF})
sv = shap.TreeExplainer(bt_full).shap_values(X_named)
shap.summary_plot(sv, X_named, show=False, max_display=10); plt.title("Replication: SHAP values for PTR (within-country z-score)")
savefig("A2_replication_shap")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
PartialDependenceDisplay.from_estimator(bt_full, v[VZ], ["g_p20_z", "var_p_z"], ax=ax)
for a, t in zip(ax, ["Real price growth, 20y (z)", "Variance detrended price (z)"]): a.set_xlabel(t)
savefig("A3_replication_pdp")
""")
md(r"""
**Reading Part A.** The table above is the evidence for the manuscript; the main points to check against it:
1. With PTR standardised within each country, the tree models reach out-of-sample R² close to the paper's.
2. A linear model performs comparably in this specification, unlike the paper's OLS figure of 0.04, so the non-linearity premium is smaller than reported.
3. The result depends strongly on which countries are held out (wide 5–95% band).
4. With the raw PTR level as target, held-out countries cannot be predicted at all: the model explains *movements* of PTR within a country, not *levels* across countries. That is exactly the distinction that matters for an investor comparing regions, and it motivates Part B.

Note: after the 2.5 IQR screen the estimation sample has fewer than the 18 JST countries (the count is printed above), because some countries lack complete feature histories.

### A.4 Diagnostics: overfitting and where the model fails (Session 12)

Following the Session 12 lab: (i) the gap between in-sample and out-of-sample R² measures overfitting (Part D of the lab); (ii) three pictures of the out-of-sample errors check for non-linearity, heteroskedasticity and fat tails (§1–3); (iii) a structural-break test asks whether a model fitted before 1946 still works after it (§6). Errors are out-of-sample: each country is predicted by a model that never saw it (grouped cross-validation by country).
""")
code(r"""
from scipy import stats
from sklearn.model_selection import cross_val_predict
gap = pd.DataFrame({"In-sample R² (median)": rep_z.groupby("model").IS.median(),
                    "Out-of-sample R² (median)": rep_z.groupby("model").OOS.median()}).loc[paper.index]
gap["Overfitting gap"] = gap.iloc[:, 0] - gap.iloc[:, 1]
gap.to_csv(OUT / "A4_overfitting_gap.csv"); display(gap.round(2))

diag_models = {"Boosted trees": GradientBoostingRegressor(n_estimators=1000, max_depth=3, learning_rate=0.01, random_state=SEED),
               "OLS": LinearRegression()}
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for i, (name, m) in enumerate(diag_models.items()):
    pred = cross_val_predict(m, v[VZ], v.ptr_z, groups=v.iso, cv=GroupKFold(6))
    e = v.ptr_z.values - pred; z = np.sort((e - e.mean()) / e.std()); q = stats.norm.ppf((np.arange(1, len(z) + 1) - .5) / len(z))
    ax[i, 0].scatter(pred, e, s=6, alpha=.4, color=NAVY); ax[i, 0].axhline(0, color=GREY, ls=":")
    ax[i, 0].set(title=f"{name}: errors vs fitted", xlabel="Predicted PTR (z)", ylabel="Error")
    ax[i, 1].scatter(v.year, e, s=6, alpha=.4, color=NAVY); ax[i, 1].axhline(0, color=GREY, ls=":")
    ax[i, 1].set(title=f"{name}: errors over time", xlabel="Year")
    ax[i, 2].scatter(q, z, s=6, color=NAVY); ax[i, 2].plot([-3.5, 3.5], [-3.5, 3.5], color=GREY, ls="--")
    ax[i, 2].set(title=f"{name}: QQ plot", xlabel="Normal quantile", ylabel="Error (std. dev.)")
    print(f"{name}: out-of-fold R² {r2_score(v.ptr_z, pred):.2f}; errors beyond 3 sd: {(np.abs(z) > 3).sum()} (normal: about {len(z) * 2 * stats.norm.sf(3):.1f})")
savefig("A4_residual_diagnostics")

early, late = v[v.year < 1946], v[v.year >= 1946]
brk = {}
for name, m in diag_models.items():
    brk[name] = {"Fit ≤1945, test ≥1946": r2_score(late.ptr_z, clone(m).fit(early[VZ], early.ptr_z).predict(late[VZ])),
                 "Fit ≥1946, test ≤1945": r2_score(early.ptr_z, clone(m).fit(late[VZ], late.ptr_z).predict(early[VZ]))}
tabA5 = pd.DataFrame(brk).T; tabA5.to_csv(OUT / "A5_structural_break.csv")
print(f"Observations: {len(early)} before 1946, {len(late)} from 1946"); display(tabA5.round(2))
""")

# ------------------------------------------------------------------ PART B
md(r"""
---
# Part B. Extension: a net-of-cost allocation signal for German regions

**Data.** AHS indices (2026 edition): quality-adjusted price (EUR/m²) and rent (EUR/m²/month) levels with standard errors, estimated from Scout24 listings. Use requires citing Ahlfeldt, Heblich and Seidel (2023, *Regional Science and Urban Economics* 98).

**Timing (look-ahead discipline).** Signal at end of year *t* uses data ≤ *t*. Because the index for *t* is only available after *t*, the position is opened in *t*+1 and earns the return of year *t*+2 (`LAG` = 1). In walk-forward training, a model predicting from signal year *T* only sees targets already realised at the end of *T*.

**Target.** Relative total return: price growth + net rental yield, minus the cross-sectional average that year. This makes it a selection problem (as in Gu, Kelly & Xiu, 2020) and removes the national cycle.

**Financial evaluation.** Top-20% equal-weight portfolio vs the equal-weight market of all regions. Costs: buy side = state transfer tax + notary 2% + agent 3.57%; sell side 1%. Headline metrics: excess return net of costs, information ratio, maximum drawdown of the excess return, turnover, break-even cost.
""")
code(r"""
AHS = "https://raw.githubusercontent.com/Ahlfeldt/AHS2023-toolkit/main/APPLICATIONS/DATA/OUTPUT/2026"
def load_ahs(level):  # level: COUNTY or PLZ
    idc = {"COUNTY": "county_id", "PLZ": "postcode_id"}[level]
    frames = {}
    for k in ["PURCH", "RENT"]:
        f = download(f"{AHS}/AHS-Index-res-{k}-{level}-2026/AHS-Index-res-{k}-{level}-2026-long.csv", f"ahs_{level.lower()}_{k.lower()}_2026.csv")
        d = pd.read_csv(f, dtype={idc: str}).rename(columns={idc: "rid"})
        d["rid"] = d.rid.str.zfill(5)
        frames[k] = d
    p = frames["PURCH"][["rid", "year", "price_qm", "lprice_qm_se", "Obs", "target_x", "target_y"]].rename(
        columns={"price_qm": "price", "lprice_qm_se": "lprice_se", "Obs": "obs_p"})
    r = frames["RENT"][["rid", "year", "price_qm", "lprice_qm_se"]].rename(columns={"price_qm": "rent", "lprice_qm_se": "lrent_se"})
    return p.merge(r, on=["rid", "year"], validate="one_to_one").sort_values(["rid", "year"]).reset_index(drop=True)

FEATURES = ["log_ptr", "ptr_vs_own_hist", "ptr_vs_nat", "price_vs_nat", "gross_yield", "dP1", "dP3", "dR1", "dR3",
            "d_logptr3", "ret_1y", "log_obs", "index_noise", "x_km", "y_km", "east"]

EAST_STATES = ["12", "13", "14", "15", "16"]  # Brandenburg, Mecklenburg-Vorpommern, Saxony, Saxony-Anhalt, Thuringia

def build_panel(df, opex=OPEX, state_from_id=True):
    df = df.copy(); g = df.groupby("rid")
    df["state"] = df.rid.str[:2] if state_from_id else "XX"
    df["east"] = df.state.isin(EAST_STATES).astype(int)  # postcodes: set from the nearest county after loading
    df["ptr"] = df.price / (12 * df.rent); df["log_ptr"] = np.log(df.ptr); df["gross_yield"] = 1 / df.ptr
    df["ret"] = df.price / g.price.shift(1) - 1 + (1 - opex) * 12 * df.rent / g.price.shift(1)
    for k in (1, 3):
        df[f"dP{k}"], df[f"dR{k}"] = g.price.pct_change(k, fill_method=None), g.rent.pct_change(k, fill_method=None)
    df["d_logptr3"] = df.log_ptr - g.log_ptr.shift(3)
    df["ptr_vs_own_hist"] = df.log_ptr - g.log_ptr.transform(lambda s: s.expanding().mean())
    df["ptr_vs_nat"] = df.log_ptr - df.groupby("year").log_ptr.transform("median")
    df["price_vs_nat"] = np.log(df.price) - df.groupby("year").price.transform(lambda s: np.log(s).median())
    df["ret_1y"], df["log_obs"] = df.ret, np.log(df.obs_p)
    df["index_noise"] = df.lprice_se + df.lrent_se
    df["x_km"], df["y_km"] = df.target_x / 1e3, df.target_y / 1e3
    df["ret_rel"] = df.ret - df.groupby("year").ret.transform("mean")
    g = df.groupby("rid")
    df["target"] = g.ret_rel.shift(-(1 + LAG))
    df["target3"] = sum(g.ret_rel.shift(-(1 + LAG + k)) for k in range(3))
    df["target_lookahead"] = g.ret_rel.shift(-1)
    df["ret_fwd"] = g.ret.shift(-(1 + LAG))
    df["ret_fwd_lookahead"] = g.ret.shift(-1)
    return df

county_raw = load_ahs("COUNTY")
county = build_panel(county_raw)
print(f"Counties: {county.rid.nunique()}, years {county.year.min()}–{county.year.max()}, rows {len(county):,}")
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
q = county.groupby("year").ptr.quantile([.1, .25, .5, .75, .9]).unstack()
ax[0].fill_between(q.index, q[.1], q[.9], color=NAVY, alpha=.15, label="10th–90th pct")
ax[0].fill_between(q.index, q[.25], q[.75], color=NAVY, alpha=.3, label="25th–75th pct")
ax[0].plot(q.index, q[.5], color=NAVY, lw=2, label="Median"); ax[0].legend()
ax[0].set(title="Price-to-rent across 401 German counties", ylabel="Years of gross rent")
last = county[county.year == county.year.max()]
sc = ax[1].scatter(last.target_x, last.target_y, c=last.ptr, cmap="viridis", s=18)
ax[1].set(title=f"PTR in {county.year.max()} (county centroids)", xticks=[], yticks=[]); ax[1].set_aspect("equal")
plt.colorbar(sc, ax=ax[1], label="PTR"); savefig("B1_ptr_overview")
""")
md(r"""
### B.1 Models, benchmarks and walk-forward validation

Benchmarks need no estimation: **Market** (all regions), **High yield** (top 20% by gross rental yield, the raw PTR rule), **Momentum** (top 20% by 3-year price growth). Learned models: Ridge, random forest, histogram gradient boosting, MLP, and their rank-average ensemble. Hyperparameters are chosen inside each training window, using its last two years as inner validation (mean rank IC).

Class workflow this follows: benchmarks with no model come first (Session 12 lab, §11; Session 3 NYC lab, §5); scaling sits inside a `Pipeline` so it is learned on training data only (Sessions 2–3 labs); settings are chosen on a validation period and the frozen model is scored once on later data (Session 12 lab, §13; Session 3 NYC lab, §6.2 and §7.2); and the test is walk-forward, never shuffled (Session 12 lab, §10).
""")
code(r"""
def scaled(m): return Pipeline([("scale", StandardScaler()), ("model", m)])
GRIDS = {
    "Ridge": [scaled(Ridge(alpha=a)) for a in [1, 10, 100]],
    "Random forest": [RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=20, max_features=0.5,
                                            n_jobs=-1, random_state=SEED) for d in [4, 8]],
    "Gradient boosting": [HistGradientBoostingRegressor(max_depth=d, learning_rate=0.05, max_iter=n, min_samples_leaf=30,
                                                        l2_regularization=1.0, random_state=SEED) for d in [2, 3] for n in [100, 300]],
    "Neural net": [scaled(MLPRegressor(hidden_layer_sizes=h, alpha=a, max_iter=2000, early_stopping=True, random_state=SEED))
                   for h in [(16,), (32, 16)] for a in [1e-2, 1e-1]],
}
rank_ic = lambda y, yhat: pd.Series(np.asarray(y)).corr(pd.Series(np.asarray(yhat)), method="spearman")

def pick(grid, tr, target, feats):
    yrs = sorted(tr.year.unique()); a, b = tr[tr.year.isin(yrs[:-2])], tr[tr.year.isin(yrs[-2:])]
    sc = [np.mean([rank_ic(bb[target], clone(m).fit(a[feats], a[target]).predict(bb[feats])) for _, bb in b.groupby("year")]) for m in grid]
    return grid[int(np.argmax(sc))]

def walk_forward(panel, target="target", h=1, lag=LAG, feats=FEATURES, grids=GRIDS, ret_col="ret_fwd"):
    data = panel.dropna(subset=feats + [target]); rows = []
    for T in range(FIRST_TEST, panel.year.max() + 1):
        tr = data[data.year <= T - h - lag]
        te = panel[panel.year == T].dropna(subset=feats + [ret_col])
        if te.empty or tr.year.nunique() < 4: continue
        out = te[["rid", "year", "state", "gross_yield", "dP3", "target", ret_col]].rename(columns={ret_col: "ret_fwd"}).copy()
        if target != "target": out["eval_target"] = te[target].values
        for name, grid in grids.items():
            out[name] = clone(pick(grid, tr, target, feats)).fit(tr[feats], tr[target]).predict(te[feats])
        rows.append(out)
    res = pd.concat(rows, ignore_index=True)
    res["Ensemble"] = res.groupby("year")[list(grids)].rank(pct=True).mean(axis=1)
    res["High yield"], res["Momentum"] = res.gross_yield, res.dP3
    return res

t0 = time.time(); oos = walk_forward(county)
print(f"{time.time()-t0:.0f}s · OOS signal years {oos.year.min()}–{oos.year.max()} · {len(oos):,} predictions")
SIGNALS = list(GRIDS) + ["Ensemble", "High yield", "Momentum"]
""")
code(r"""
def stat_table(res, signals, target="target"):
    rows = []
    for s in signals:
        ic = res.dropna(subset=[target]).groupby("year").apply(lambda d: rank_ic(d[target], d[s]))
        rows.append({"Signal": s, "Mean rank IC": ic.mean(), "IC t-stat": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)),
                     "Years IC>0": f"{(ic > 0).sum()}/{len(ic)}"})
    return pd.DataFrame(rows).set_index("Signal")
tabB1 = stat_table(oos, SIGNALS); tabB1.to_csv(OUT / "B1_rank_ic.csv"); tabB1.round(3)
""")
code(r"""
def buy_cost(rid, state):
    return ((TRANSFER_TAX.get(state, AVG_TAX)) + NOTARY + AGENT) / 100

def backtest(res, signal, top=TOP_Q, buffer=None, cost_mult=1.0):
    held, out = set(), []
    for y in sorted(res.year.unique()):
        d = res[res.year == y].dropna(subset=["ret_fwd"]); n = max(1, int(round(top * len(d))))
        order = d.sort_values(signal, ascending=False).rid.tolist()
        if buffer and held:
            ok = set(order[:int(round(buffer * len(d)))])
            keep = [r for r in order if r in held and r in ok][:n]
            chosen = keep + [r for r in order if r not in keep][:n - len(keep)]
        else:
            chosen = order[:n]
        new = set(chosen); buys, sells = new - held, held - new
        st = d.set_index("rid").state
        cost = cost_mult * (sum(buy_cost(r, st[r]) for r in buys) + (len(sells) * SELL_SIDE / 100 if held else 0)) / n
        pr = d[d.rid.isin(new)].ret_fwd.mean()
        out.append({"year": y, "port": pr, "market": d.ret_fwd.mean(), "turnover": len(buys) / n if held else 1.0, "cost": cost})
        held = new
    bt = pd.DataFrame(out).set_index("year")
    bt["excess"] = bt.port - bt.market; bt["excess_net"] = bt.excess - bt.cost
    return bt

def max_dd(x): w = (1 + x).cumprod(); return (w / w.cummax() - 1).min()
# 3-month Euribor, annual average (%), by return year: ECB (2015-2023) and global-rates.com (2024-2025)
EURIBOR3M = {2015: -0.020, 2016: -0.265, 2017: -0.329, 2018: -0.322, 2019: -0.357, 2020: -0.427, 2021: -0.549,
             2022: 0.348, 2023: 3.433, 2024: 3.572, 2025: 2.178}
def perf(bt):
    ex, en, to = bt.excess, bt.excess_net, bt.turnover.iloc[1:].mean()
    rf = pd.Series(bt.index + 1 + LAG, index=bt.index).map(EURIBOR3M) / 100   # signal year t earns the return of t+1+LAG
    net = bt.port - bt.cost; xs, xm = net - rf, bt.market - rf
    return {"Portfolio return": bt.port.mean(), "Market return": bt.market.mean(), "Excess gross": ex.mean(),
            "Excess net": en.mean(), "Volatility (net return)": net.std(ddof=1), "Sharpe net": xs.mean() / xs.std(ddof=1),
            "Market volatility": bt.market.std(ddof=1), "Market Sharpe": xm.mean() / xm.std(ddof=1),
            "IR net": en.mean() / en.std(ddof=1), "Max DD (net excess)": max_dd(en),
            "Turnover": to, "Break-even round-trip cost": ex.mean() / to if to > 0 else np.nan, "Years": len(bt)}

def perf_table(res, signals, **kw):
    return pd.DataFrame({s: perf(backtest(res, s, **kw)) for s in signals}).T

FMT = {c: "{:.2%}" for c in ["Portfolio return", "Market return", "Excess gross", "Excess net", "Volatility (net return)", "Market volatility", "Max DD (net excess)", "Turnover", "Break-even round-trip cost"]} | {"Sharpe net": "{:.2f}", "Market Sharpe": "{:.2f}", "IR net": "{:.2f}", "Years": "{:.0f}"}
tabB2 = pd.concat({"Strict top 20%": perf_table(oos, SIGNALS), "With 40% holding buffer": perf_table(oos, SIGNALS, buffer=BUFFER)})
tabB2.to_csv(OUT / "B2_backtest_county.csv"); tabB2.style.format(FMT)
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
for s, col in [("High yield", GREY), ("Ensemble", ORANGE), ("Gradient boosting", NAVY), ("Momentum", RED)]:
    b = backtest(oos, s, buffer=BUFFER); ax[0].plot(b.index + 1 + LAG, (1 + b.excess_net).cumprod(), label=s, color=col, lw=2)
ax[0].axhline(1, color="k", lw=.8); ax[0].set(title="Cumulative excess return vs market, net of costs (40% buffer)", xlabel="Return year", ylabel="Growth of 1"); ax[0].legend()
b1, b2 = backtest(oos, "High yield", buffer=BUFFER), backtest(oos, "Ensemble", buffer=BUFFER)
w = .27; x = b1.index + 1 + LAG
ax[1].bar(x - w, b1.port, w, color=GREY, label="High yield"); ax[1].bar(x, b2.port, w, color=ORANGE, label="ML ensemble")
ax[1].bar(x + w, b1.market, w, color=NAVY, label="Market"); ax[1].legend()
ax[1].set(title="Annual total return (index based)", xlabel="Return year"); ax[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: f"{v_:.0%}"))
savefig("B2_backtest")
""")
md(r"""
### B.2 Why the timing discipline matters

The same pipeline is re-run ignoring the publication lag (`LAG` = 0): the signal formed at the end of *t* earns the return of *t*+1, which no investor could have captured.
""")
code(r"""
oos_la = walk_forward(county, target="target_lookahead", lag=0, ret_col="ret_fwd_lookahead")
oos_la["target"] = oos_la["eval_target"]
cmp_rows = {}
for s in ["Ridge", "Gradient boosting", "Ensemble", "High yield"]:
    cmp_rows[s] = {"IC honest": stat_table(oos, [s]).iloc[0, 0], "IC look-ahead": stat_table(oos_la, [s]).iloc[0, 0],
                   "Excess net honest": perf(backtest(oos, s, buffer=BUFFER))["Excess net"],
                   "Excess net look-ahead": perf(backtest(oos_la, s, buffer=BUFFER))["Excess net"]}
tabB3 = pd.DataFrame(cmp_rows).T; tabB3.to_csv(OUT / "B3_lookahead.csv")
tabB3.style.format({"IC honest": "{:.3f}", "IC look-ahead": "{:.3f}", "Excess net honest": "{:.2%}", "Excess net look-ahead": "{:.2%}"})
""")
md("### B.3 What the German model learns (SHAP)")
code(r"""
train_all = county.dropna(subset=FEATURES + ["target"])
gb = clone(pick(GRIDS["Gradient boosting"], train_all, "target", FEATURES)).fit(train_all[FEATURES], train_all.target)
Xs = train_all[FEATURES].sample(2000, random_state=SEED)
sv_de = shap.TreeExplainer(gb).shap_values(Xs)
shap.summary_plot(sv_de, Xs, show=False, max_display=12); plt.title("SHAP: drivers of predicted relative return (counties)")
savefig("B3_shap_germany")
""")
md(r"""
### B.4 Class diagnostics: validation curve, permutation importance and grouped Shapley values (Session 3)

Three checks from the Session 3 NYC lab, run on one chronological split: fit on signal years ≤ 2016, validate on 2017–2019 (all targets realised by 2021).
1. **Depth validation curve** (§6.2): training vs validation rank IC as tree depth grows. A widening gap is overfitting.
2. **Permutation importance** (§9.1): how much the validation rank IC falls when one feature is shuffled.
3. **Grouped Shapley values** (§9.3): exact Shapley values for four feature groups (valuation, momentum, location, data quality), computed from all 16 coalitions against a background of 64 training county-years, as in the lab. Averaged as mean |contribution| over 300 validation county-years.

These are diagnostics only: they do not change any model used in the backtests.
""")
code(r"""
from sklearn.inspection import permutation_importance
tr4 = train_all[train_all.year <= 2016]; va4 = train_all[train_all.year.between(2017, 2019)]
mean_ic = lambda d, p: pd.Series(p, index=d.index).groupby(d.year).apply(lambda s: rank_ic(d.loc[s.index, "target"], s)).mean()
curve = []
for depth in [1, 2, 3, 4, 6, 8, None]:
    m = HistGradientBoostingRegressor(max_depth=depth, learning_rate=0.05, max_iter=300, min_samples_leaf=30,
                                      l2_regularization=1.0, random_state=SEED).fit(tr4[FEATURES], tr4.target)
    curve.append({"Depth": "None" if depth is None else str(depth), "Training rank IC": mean_ic(tr4, m.predict(tr4[FEATURES])),
                  "Validation rank IC": mean_ic(va4, m.predict(va4[FEATURES]))})
curve = pd.DataFrame(curve).set_index("Depth"); curve.to_csv(OUT / "B4_depth_validation.csv"); display(curve.round(3))

gb4 = clone(pick(GRIDS["Gradient boosting"], tr4, "target", FEATURES)).fit(tr4[FEATURES], tr4.target)
ic_scorer = lambda est, X, y: rank_ic(y, est.predict(X))
pi = permutation_importance(gb4, va4[FEATURES], va4.target, scoring=ic_scorer, n_repeats=10, random_state=SEED)
perm = pd.Series(pi.importances_mean, index=FEATURES).sort_values()

GROUPS = {"Valuation": ["log_ptr", "ptr_vs_own_hist", "ptr_vs_nat", "price_vs_nat", "gross_yield", "d_logptr3"],
          "Momentum": ["dP1", "dP3", "dR1", "dR3", "ret_1y"], "Location": ["x_km", "y_km", "east"],
          "Data quality": ["log_obs", "index_noise"]}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATURES)
bg = tr4.sample(64, random_state=SEED)[FEATURES]; cases = va4.sample(300, random_state=SEED)[FEATURES]
names_g = list(GROUPS); mG = len(names_g)
from math import factorial
w = {s: factorial(s) * factorial(mG - s - 1) / factorial(mG) for s in range(mG)}
phi = np.zeros((len(cases), mG))
for ci_, (_, row) in enumerate(cases.iterrows()):
    val = {}
    for mask in range(2 ** mG):
        hyb = bg.astype(float).copy()
        for jg, gname in enumerate(names_g):
            if mask & (1 << jg): hyb.loc[:, GROUPS[gname]] = np.tile(row[GROUPS[gname]].to_numpy(dtype=float), (len(hyb), 1))
        val[mask] = gb4.predict(hyb).mean()
    for jg in range(mG):
        phi[ci_, jg] = sum(w[bin(mask).count("1")] * (val[mask | (1 << jg)] - val[mask]) for mask in range(2 ** mG) if not mask & (1 << jg))
gshap = pd.Series(np.abs(phi).mean(axis=0), index=names_g).sort_values()
pd.DataFrame({"Mean |grouped Shapley|": gshap}).to_csv(OUT / "B4_grouped_shapley.csv")
perm.rename("Permutation importance (drop in validation rank IC)").to_csv(OUT / "B4_permutation_importance.csv")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
curve.plot(ax=ax[0], marker="o", color=[NAVY, ORANGE]); ax[0].set(title="Depth must earn its complexity (validation 2017–19)", ylabel="Mean rank IC", xlabel="Maximum tree depth")
perm.tail(10).plot.barh(ax=ax[1], color=NAVY); ax[1].set(title="Permutation importance (top 10)", xlabel="Drop in validation rank IC")
gshap.plot.barh(ax=ax[2], color=ORANGE); ax[2].set(title="Grouped Shapley values", xlabel="Mean |contribution| to predicted relative return")
savefig("B4_class_diagnostics")
""")

# ------------------------------------------------------------------ PART C
md(r"""
---
# Part C. Searching for an ML edge (pre-declared and fully reported)

Part B shows that the ML signal carries information but does not beat the yield rule after costs. Part C searches for an edge at the **postcode level** (~8,200 regions, 20× the cross-section), with additional **pre-sample covariates** from the AHS replication package: household income (2005/06), income inequality, distance to the local CBD, settlement type, greenery and tree cover, social-media photo density (amenities), and labour-market-region price and rent trends.

To limit data snooping, **every variant tried is reported**, all on the same window (return years from 2019, signal years 2017–2023), and the round in which each was added is recorded. Round 1 was declared before any postcode result was seen. Round 2 fixes the loss function after round 1 showed the models underperform their own best input. Round 3 tests a structured, valuation-based forecast.

This follows two class warnings: testing many strategies and keeping the best produces false winners (backtest overfitting, Session 5 lecture and Session 12 lab, §13), and a model must beat the rules of thumb before it is worth having (Session 12 lab, §11).

Postcode costs use an average transfer tax of 5.5% (postcodes do not map one-to-one to states). Gradient boosting is the workhorse here for compute reasons.
""")
code(r"""
plz = build_panel(load_ahs("PLZ"), state_from_id=False)
# East dummy for postcodes: the state of the nearest county centroid (same coordinate system). An x-coordinate
# cut-off would mislabel 66 of 401 counties (eastern Bavaria vs western Thuringia and Saxony-Anhalt).
from scipy.spatial import cKDTree
_cc = county_raw.groupby("rid")[["target_x", "target_y"]].first()
_, _nn = cKDTree(_cc.values).query(plz[["target_x", "target_y"]].values)
plz["east"] = np.isin(_cc.index.str[:2].values[_nn], EAST_STATES).astype(int)
BASE = "https://raw.githubusercontent.com/Ahlfeldt/AHS2023-toolkit/main/APPLICATIONS/DATA/INPUT"
cov = pd.read_stata(download(f"{BASE}/postcode_covariats.dta", "postcode_covariats.dta"))
sst = pd.read_stata(download(f"{BASE}/postcode_Siedlungsstrukturtyp.dta", "postcode_Siedlungsstrukturtyp.dta"))
for c in (cov, sst): c["rid"] = c.postcode_id.astype(int).astype(str).str.zfill(5)
plz = plz.merge(cov.drop(columns="postcode_id"), on="rid", how="left").merge(sst[["rid", "sgtypd"]], on="rid", how="left")
plz["log_income"], plz["log_photos"], plz["log_dist"] = np.log(plz.income_mean), np.log1p(plz.photos), np.log1p(plz.dist_km)
plz["sgtypd"] = pd.to_numeric(plz.sgtypd, errors="coerce")
llm = plz.groupby(["llm_id", "year"])[["dP3", "dR3"]].median().add_prefix("llm_").reset_index()
plz = plz.merge(llm, on=["llm_id", "year"], how="left").sort_values(["rid", "year"]).reset_index(drop=True)
plz["dR3_vs_llm"] = plz.dR3 - plz.llm_dR3
EXTRA = ["log_income", "income80_20", "log_photos", "log_dist", "ndvi", "percent_tree_cover", "sgtypd", "llm_dP3", "llm_dR3", "dR3_vs_llm"]
FEAT1 = FEATURES + EXTRA
plz = plz.dropna(subset=FEAT1).copy()
plz["yr_rank"] = plz.groupby("year").gross_yield.rank(pct=True)
plz["target_rank"] = plz.groupby("year").target.rank(pct=True) - 0.5
plz["target3_rank"] = plz.groupby("year").target3.rank(pct=True) - 0.5
g = plz.groupby("rid"); plz["rent_g3_fwd"] = (g.rent.shift(-(LAG + 3)) / g.rent.shift(-LAG)) ** (1 / 3) - 1
print(f"Postcodes: {plz.rid.nunique():,}, rows {len(plz):,}")
""")
code(r"""
HGB = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=50, l2_regularization=1.0, random_state=SEED)
GB_GRID = {"GB": GRIDS["Gradient boosting"]}

def wf_single(target, h, feats, model=None, univ=None, clf=False):
    data = plz.dropna(subset=[target]);  rows = []
    if univ: data = data[data.yr_rank >= 1 - univ]
    for T in range(FIRST_TEST, plz.year.max() + 1):
        tr = data[data.year <= T - h - LAG]; te = plz[plz.year == T].dropna(subset=["ret_fwd"])
        if te.empty or tr.year.nunique() < 4: continue
        out = te[["rid", "year", "state", "ret_fwd", "gross_yield", "yr_rank", "target", "dR3", "rent_g3_fwd"]].copy()
        if clf:
            y = (tr[target] <= tr.groupby("year")[target].transform(lambda s: s.quantile(.3))).astype(int)
            out["p"] = HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=200, min_samples_leaf=30,
                                                      random_state=SEED).fit(tr[feats], y).predict_proba(te[feats])[:, 1]
        else:
            m = model if model is not None else pick(GRIDS["Gradient boosting"], tr, target, feats)
            out["p"] = clone(m).fit(tr[feats], tr[target]).predict(te[feats])
        rows.append(out)
    return pd.concat(rows, ignore_index=True)

def smooth(r):
    r = r.sort_values(["rid", "year"]).copy(); r["p"] = r.groupby("rid").p.transform(lambda s: s.rolling(3, min_periods=1).mean()); return r

t0 = time.time(); P = {}
P["base h3"] = wf_single("target3", 3, FEATURES)
P["cov h3"] = wf_single("target3", 3, FEAT1)
P["cov h1"] = wf_single("target", 1, FEAT1)
P["trap clf"] = wf_single("target3", 3, FEAT1, univ=0.4, clf=True)
P["rank h3"] = wf_single("target3_rank", 3, FEAT1, HistGradientBoostingRegressor(**HGB))
P["rank h1"] = wf_single("target_rank", 1, FEAT1, HistGradientBoostingRegressor(**HGB))
P["abs-loss h3"] = wf_single("target3", 3, FEAT1, HistGradientBoostingRegressor(loss="absolute_error", **HGB))
mono = [1 if f == "gross_yield" else (-1 if f in ("log_ptr", "ptr_vs_nat") else 0) for f in FEAT1]
P["rank+mono h3"] = wf_single("target3_rank", 3, FEAT1, HistGradientBoostingRegressor(monotonic_cst=mono, **HGB))
P["rent growth"] = wf_single("rent_g3_fwd", 3, FEAT1, HistGradientBoostingRegressor(**HGB))
print(f"Part C models: {time.time()-t0:.0f}s")
""")
code(r"""
def ev(r, sig="p", **kw):
    r = r[r.year >= EVAL_FROM]; return perf(backtest(r, sig, **kw))
def ic_of(r, sig="p"):
    r = r[r.year >= EVAL_FROM].dropna(subset=["target"]); return r.groupby("year").apply(lambda d: rank_ic(d.target, d[sig])).mean()

rows = []
def add(rnd, name, r, sig="p", ic=True):
    for lab, kw in [("strict", {}), ("buffer", {"buffer": BUFFER})]:
        rows.append({"Round": rnd, "Variant": name, "Rule": lab, "Rank IC": ic_of(r, sig) if ic else np.nan, **ev(r, sig, **kw)})

hy = P["base h3"].copy(); hy["s"] = hy.gross_yield
add(0, "Benchmark: high yield (PTR rule)", hy, "s")
add(1, "GB, base features, 3y target", P["base h3"])
add(1, "GB + covariates, 3y target", P["cov h3"])
add(1, "GB + covariates, 1y target", P["cov h1"])
for k in ["base h3", "cov h3", "cov h1"]:
    add(1, f"Smoothed signal (3y avg), {k}", smooth(P[k]))
    b = P[k].copy(); b["s"] = b.yr_rank + 0.5 * b.groupby("year").p.rank(pct=True)
    add(1, f"Blend: yield rank + ML rank, {k}", b, "s", ic=False)
vt = P["trap clf"].copy(); risk = vt.groupby("year").p.rank(pct=True)
for q_ in (.15, .30):
    vt["s"] = vt.yr_rank - np.where(risk >= 1 - q_, 1.0, 0.0)
    add(1, f"Yield rule + value-trap veto (riskiest {int(q_*100)}%)", vt, "s", ic=False)
for k, lab in [("rank h3", "Rank target, 3y"), ("rank h1", "Rank target, 1y"), ("abs-loss h3", "Absolute-error loss, 3y"),
               ("rank+mono h3", "Rank target + monotone in yield, 3y")]:
    add(2, lab, P[k]); add(2, lab + ", smoothed", smooth(P[k]))
rg = P["rent growth"].copy()
rg["s"] = (1 - OPEX) * rg.gross_yield + rg.p
add(3, "Gordon score: net yield + ML rent-growth forecast", rg, "s", ic=False)
rg["s2"] = (1 - OPEX) * rg.gross_yield + ((1 + rg.dR3) ** (1 / 3) - 1)
add(3, "Gordon score: net yield + past rent growth", rg, "s2", ic=False)
ok = rg[rg.year >= EVAL_FROM].dropna(subset=["rent_g3_fwd"])
print("Rent-growth forecast, rank IC:", round(ok.groupby("year").apply(lambda d: rank_ic(d.rent_g3_fwd, d.p)).mean(), 3),
      "| R²:", round(r2_score(ok.rent_g3_fwd, ok.p), 3))

tabC = pd.DataFrame(rows); tabC.to_csv(OUT / "C1_ml_search.csv", index=False)
best = tabC.sort_values("Excess net", ascending=False).head(8)
print(f"{tabC.Variant.nunique()} variants x 2 portfolio rules = {len(tabC)} backtests. Top 8 by net excess return:")
best[["Round", "Variant", "Rule", "Rank IC", "Excess gross", "Excess net", "Sharpe net", "IR net", "Turnover"]].style.format(
    {"Rank IC": "{:.3f}", "Excess gross": "{:.2%}", "Excess net": "{:.2%}", "Sharpe net": "{:.2f}", "IR net": "{:.2f}", "Turnover": "{:.0%}"})
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 5.5))
bb = tabC[tabC.Rule == "buffer"]
is_bm = bb.Variant.str.startswith("Benchmark")
ax.scatter(bb.Turnover[~is_bm], bb["Excess net"][~is_bm], c=bb.Round[~is_bm], cmap="Blues", vmin=0, vmax=3.5, s=60, edgecolor=NAVY, label="ML variants (shade = round)")
ax.scatter(bb.Turnover[is_bm], bb["Excess net"][is_bm], color=ORANGE, s=160, marker="*", label="High-yield rule")
ax.axhline(0, color="k", lw=.8)
ax.set(xlabel="Annual turnover", ylabel="Excess return vs market, net of costs", title="Every ML variant vs the PTR rule (postcodes, 40% buffer)")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: f"{v_:.0%}")); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _: f"{v_:.1%}"))
ax.legend(); savefig("C1_ml_search")
""")

# ------------------------------------------------------------------ PART D
md(r"""
---
# Part D. Robustness (counties)

1. **Operating costs** of 15%, 25% and 35% of gross rent (Vogt uses 35% for his net risk premium).
2. **Index noise:** drop the noisiest 10% of county-years (by estimated standard error) before forming portfolios.
3. **Regimes** by return year: late boom (≤ 2021) vs rate shock (≥ 2022).
4. **Transaction-cost multiplier** 0.5× to 1.5×.
5. **Block bootstrap** (2-year blocks, 5,000 draws) confidence interval for the net excess return of the PTR rule and of the ML ensemble, and of their difference.
""")
code(r"""
rob = []
for opex in (0.15, 0.25, 0.35):
    pan = build_panel(county_raw, opex=opex)
    r = oos[["rid", "year", "state", "High yield", "Ensemble", "Gradient boosting"]].merge(pan[["rid", "year", "ret_fwd"]], on=["rid", "year"])
    for s in ["High yield", "Ensemble", "Gradient boosting"]:
        rob.append({"Check": f"OPEX {int(opex*100)}%", "Signal": s, **perf(backtest(r, s, buffer=BUFFER))})
noisy = county.index_noise.quantile(.9)
r = oos.merge(county[["rid", "year", "index_noise"]], on=["rid", "year"]); r = r[r.index_noise <= noisy]
for s in ["High yield", "Ensemble", "Gradient boosting"]:
    rob.append({"Check": "Drop noisiest 10%", "Signal": s, **perf(backtest(r, s, buffer=BUFFER))})
for s in ["High yield", "Ensemble", "Gradient boosting"]:
    b = backtest(oos, s, buffer=BUFFER); ry = b.index + 1 + LAG
    for lab, m in [("Return years ≤2021", ry <= 2021), ("Return years ≥2022", ry >= 2022)]:
        rob.append({"Check": lab, "Signal": s, **perf(b[m])})
    for cm in (0.5, 1.5):
        rob.append({"Check": f"Costs x{cm}", "Signal": s, **perf(backtest(oos, s, buffer=BUFFER, cost_mult=cm))})
tabD = pd.DataFrame(rob); tabD.to_csv(OUT / "D1_robustness.csv", index=False)
tabD.pivot(index="Check", columns="Signal", values="Excess net").style.format("{:.2%}")
""")
md(r"""
**Holding-buffer sensitivity.** The 40% buffer was fixed before any backtest and never tuned. To show the result does not hinge on that one number, every county signal is re-run with no buffer and with 30%, 40% and 50% buffers (all reported, whatever they show).
""")
code(r"""
buf = []
for lab, bu in [("No buffer", None), ("30%", 0.30), ("40% (main)", 0.40), ("50%", 0.50)]:
    for s in SIGNALS:
        p = perf(backtest(oos, s, buffer=bu))
        buf.append({"Buffer": lab, "Signal": s, **p})
tabBuf = pd.DataFrame(buf); tabBuf.to_csv(OUT / "D4_buffer_sensitivity.csv", index=False)
tabBuf.pivot(index="Signal", columns="Buffer", values="Excess net")[["No buffer", "30%", "40% (main)", "50%"]].style.format("{:+.2%}")
""")
code(r"""
def block_boot(x, n=5000, block=2, seed=SEED):
    rng = np.random.default_rng(seed); x = np.asarray(x); T = len(x); means = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) % T for s in rng.integers(0, T, int(np.ceil(T / block)))])[:T]
        means.append(x[idx].mean())
    return np.percentile(means, [5, 95])
bh, be = backtest(oos, "High yield", buffer=BUFFER), backtest(oos, "Ensemble", buffer=BUFFER)
ci = pd.DataFrame({"Mean": [bh.excess_net.mean(), be.excess_net.mean(), (bh.excess_net - be.excess_net).mean()],
                   "90% CI": [block_boot(bh.excess_net), block_boot(be.excess_net), block_boot(bh.excess_net - be.excess_net)]},
                  index=["PTR rule, net excess", "ML ensemble, net excess", "PTR rule minus ML"])
ci["90% CI"] = ci["90% CI"].apply(lambda a: f"{a[0]:.2%} to {a[1]:.2%}")
ci.to_csv(OUT / "D2_bootstrap.csv"); ci.style.format({"Mean": "{:.2%}"})
""")

md(r"""
### D.3 Is the PTR rule just "buy East Germany"? Unsupervised market types (Session 4)

Counties are clustered by **pre-sample** characteristics (2007–2010 averages of PTR, relative price level, price and rent growth, market depth and index noise, plus the East dummy), using k-means on standardised features. As in the Session 4 lab, k is chosen with the elbow method and the silhouette coefficient plus interpretability, and PCA (with its scree plot) is used for the plot. Both rules are then re-run *within* each market type. If the PTR rule only worked because it loads on cheap eastern regions, its advantage would disappear inside clusters.
""")
code(r"""
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
CL = ["log_ptr", "price_vs_nat", "dR1", "dP1", "log_obs", "index_noise", "east"]
pre = county[county.year <= 2010].groupby("rid")[CL].mean().dropna()
Zc = StandardScaler().fit_transform(pre)
sil = {k: silhouette_score(Zc, KMeans(k, n_init=20, random_state=SEED).fit_predict(Zc)) for k in range(2, 7)}
print("Silhouette by k:", {k: round(v_, 3) for k, v_ in sil.items()})
K = 3  # k=2 has the highest silhouette but only splits East/West; k=3 separates expensive from rural West at a small silhouette cost
pre["cluster"] = KMeans(K, n_init=20, random_state=SEED).fit_predict(Zc)
inertia = {k: KMeans(k, n_init=20, random_state=SEED).fit(Zc).inertia_ for k in range(1, 9)}
pc_all = PCA().fit(Zc)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(list(inertia), list(inertia.values()), marker="o", color=NAVY); ax[0].set(title="Elbow method", xlabel="k", ylabel="Within-cluster sum of squares")
ax[1].plot(list(sil), list(sil.values()), marker="o", color=ORANGE); ax[1].axvline(K, color=GREY, ls=":"); ax[1].set(title="Silhouette coefficient", xlabel="k")
ax[2].bar(range(1, len(CL) + 1), pc_all.explained_variance_ratio_, color=NAVY)
ax[2].plot(range(1, len(CL) + 1), pc_all.explained_variance_ratio_.cumsum(), color=ORANGE, marker="o"); ax[2].set(title="PCA scree plot", xlabel="Component", ylabel="Share of variance")
savefig("D3b_choosing_k")
pc = PCA(2).fit(Zc); xy = pc.transform(Zc)
fig, ax = plt.subplots(figsize=(7, 4.5))
for c in range(K):
    m = pre.cluster.values == c; ax.scatter(xy[m, 0], xy[m, 1], s=14, label=f"Type {c} (n={m.sum()})")
ax.set(xlabel=f"PC1 ({pc.explained_variance_ratio_[0]:.0%})", ylabel=f"PC2 ({pc.explained_variance_ratio_[1]:.0%})", title="German county market types (k-means on 2007–10 data)"); ax.legend()
savefig("D3_clusters")
prof = pre.groupby("cluster")[CL].mean(); prof["Counties"] = pre.cluster.value_counts()
display(prof.round(2))
o = oos.merge(pre.cluster.reset_index(), on="rid"); rows = []
for c, d in o.groupby("cluster"):
    for s in ["High yield", "Ensemble"]:
        p = perf(backtest(d, s, buffer=BUFFER)); rows.append({"Market type": c, "Signal": s, "Excess gross": p["Excess gross"], "Excess net": p["Excess net"], "Turnover": p["Turnover"]})
tabD3 = pd.DataFrame(rows); tabD3.to_csv(OUT / "D3_within_clusters.csv", index=False)
tabD3.pivot(index="Market type", columns="Signal", values="Excess net").style.format("{:.2%}")
""")

md(r"""
---
# Summary of findings

* **Replication.** On the paper's own target (raw PTR, held-out countries) the out-of-sample fit is not reproduced (boosted trees: median R² 0.04 over 20 splits, vs 0.48 in the paper); it is reproduced only after standardising PTR within each country, which is my change (trees 0.55, OLS 0.59). Linear models do about as well, results depend heavily on which countries are held out, and *levels* across countries are not predictable.
* **Extension.** ML forecasts rank German regions' future relative returns significantly (positive rank IC in every year), but their gross edge is smaller than the simple yield rule's and is consumed by turnover. With German round-trip costs of about 10–13% (about 12% at the average transfer tax), the PTR rule with a 40% holding buffer delivers the best net excess return (+2.49% a year vs −1.10% for the ML ensemble; turnover 7.5% vs 39%). It wins at every buffer tested (none, 30%, 40%, 50%). On the Sharpe ratio the two are close (1.39 vs 1.44), and with nine test years the rule's own excess return is not statistically significant; its advantage over the ensemble is (90% interval +1.5% to +6.0%).
* **ML search.** At postcode level the rule earns +2.90% a year net; no variant of 22 (covariates, losses, value-trap veto, smoothing, cost-aware ranking, structured rent-growth forecasts) beats the PTR rule net of costs. Rent growth is not predictable across postcodes.
* **Limitations.** Index (not investable) returns; hedonic smoothing and estimation noise; only around 7–9 out-of-sample years; today's transfer-tax rates; the AHS vintage re-estimates history.

# Use of generative AI
I used Claude (Anthropic) throughout this project: to explain the methods and the project's logic to me, to search for literature and data sources, to improve and debug the code, to write a first draft of the manuscript, which I then revised, and to review drafts against the grading rubric and suggest revisions. To verify the outputs, I re-ran the full notebook from start to finish in a new session, opened through the public link without my account, and confirmed that it reproduces the reported results. I also had every reference and every number in the text checked against the original sources and the results files.

# References
Ahlfeldt, G., Heblich, S. & Seidel, T. (2023). Micro-geographic property price and rent indices. *Regional Science and Urban Economics* 98, 103836. · Gu, S., Kelly, B. & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *RFS* 33(5). · Jordà, Ò., Schularick, M. & Taylor, A. (2017). Macrofinancial History and the New Business Cycle Facts. *NBER Macroeconomics Annual* 31. · Jordà, Ò., Knoll, K., Kuvshinov, D., Schularick, M. & Taylor, A. (2019). The Rate of Return on Everything. *QJE* 134(3). · López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. · Vogt, J. (2025). Understanding Price-to-Rent Ratios through Simulation-Based Distributions and Explainable Machine Learning. *Real Estate Management and Valuation* 33(3), 36–48.

**Course material used** (Gisbert, AI for Finance, IE 2026): Session 2 lab (pipelines, regularised linear models, ensembles); Session 3 NYC lab (benchmarks, validation curve, chronological model selection, permutation importance, partial dependence, grouped Shapley values); Session 4 lab (k-means, elbow, silhouette, PCA); Session 5 lecture (look-ahead bias, embargo, backtest overfitting); Session 12 lab (residual diagnostics, structural breaks, walk-forward test, benchmarks first, train/validation/test, overfitting).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1]); print("wrote", sys.argv[1])
