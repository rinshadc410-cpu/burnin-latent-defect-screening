# Latent Defect Screening in Electronic Component Burn-In

Course project for **CSE276 Artificial Intelligence Foundations (CA1)**, aligned with **Smart India Hackathon 2026 (PS SIH26170, ISRO)**. Instead of checking whether a component's burn-in measurement exceeds fixed static limits, this project models early parametric **drift** of series capacitance ($C_s$ at $\approx 100.03\text{ Hz}$) during the first 20% of an accelerated electrical-overstress test ($1{,}021.1\text{ h}$, 55 of 73 EIS records) using leave-one-out evaluation across all 24 capacitors, comparing a static-limit baseline against Isolation Forest and balanced Logistic Regression, with reproducible outputs and an interactive Streamlit screening dashboard.

## Dataset and Raw File Placement

- **Source:** NASA Prognostics Data Repository — *12. Capacitor Electrical Stress* (`ES10.mat`, `ES12.mat`, `ES14.mat`; 8 capacitors $\text{C1}\dots\text{C8}$ per stress file, 73 EIS records over $5{,}105.5\text{ h}$).
- **Important format note:** The `.mat` files are MATLAB v7.3 (HDF5) archives (`scipy.io.loadmat` raises `NotImplementedError`), so `src/load_data.py` inspects and reads them with `h5py` and verifies $|Z|$, $\text{Phase}(Z)$, and $C_s = 1/(2\pi f |\text{Im}\,Z|)$ across all 89,352 positive-frequency sweep points before extracting the series.
- **Where to place raw files** (excluded from git via `.gitignore`):
  ```text
  data/raw/capacitor/12. Capacitor Electrical Stress/
    ES10.mat
    ES12.mat
    ES14.mat
  ```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to Run

1. **Run the full reproducible pipeline** (verifies `.mat` data and regenerates `results/`, `figures/`, and `app/` data files):
   ```powershell
   python run_pipeline.py
   ```
2. **Launch the Streamlit screening dashboard** (reads saved artifacts from `app/`; does not retrain models):
   ```powershell
   python -m streamlit run app/dashboard.py
   ```
3. **Run unit tests**:
   ```powershell
   python -m pytest -v
   ```

## Results (Leave-One-Out over 24 Parts)

Within each stress file, the 2 capacitors with the largest whole-test capacitance loss (mean of last 3 records vs. first 3 records) are labelled `defective = 1` (6 defective, 18 good; random-guess PR-AUC = `0.250`). All models use only data inside the burn-in window ($\le 1{,}021.1\text{ h}$), with per-file z-score standardization and static limits recomputed inside each leave-one-out fold.

| Method | Operating Point | Threshold | Escape Rate | False Reject Rate | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Static limit (baseline) | Matched FRR ($k=2$ good rejects) | `2.237` $\sigma$ | `100.0%` | `11.1%` | `0.228` |
| Static limit (baseline) | Literal $3.0\sigma$ rule | `3.000` $\sigma$ | `100.0%` | `5.6%` | `0.228` |
| Isolation Forest (200 trees, 5 seeds) | Matched FRR ($k=2$ good rejects) | `0.605` | `100.0%` | `11.1%` | `0.217` |
| **Logistic Regression (balanced, drift)** | **Matched FRR ($k=2$ good rejects)** | **`0.729`** | **`66.7%`** | **`11.1%`** | **`0.466`** |

### Key Findings

- **Static limits miss every latent defect here:** At both the literal $3\sigma$ threshold (`5.6%` FRR) and the matched `11.1%` FRR operating point, the static end-of-window baseline has a `100.0%` escape rate and `0.228` PR-AUC (below random guessing at `0.250`).
- **Supervised drift scoring ranks defects higher, but with high uncertainty:** Balanced Logistic Regression achieves `0.466` PR-AUC and reduces escape rate to `66.7%` at `11.1%` FRR (catching `ES12 C7` and `ES14 C4`, which static limits pass), driven primarily by `total_change` (coef `-1.552`, drop-one PR-AUC `0.312`) and `largest_step` (coef `-0.861`, drop-one PR-AUC `0.390`).
- **Unsupervised Isolation Forest does not beat static limits:** With 5 features and only 23 training samples per fold, Isolation Forest obtains `0.217` PR-AUC and `100.0%` escape rate.
- **Label-shuffling significance check (2,000 permutations, 2 defects/file, seed 0, rows sorted by `["file", "cap", "record"]`):** Shuffled-label LOO Logistic Regression yields mean PR-AUC `0.321`, 95th percentile `0.609`, and `15.6%` (`p = 0.156`) of shuffles $\ge 0.466`.

## Limitations

- **Stand-in accelerated-aging data:** The NASA capacitor electrical-overstress test is a proxy for component burn-in, not real factory burn-in screening.
- **Proxy relative labels, not real failures:** No ground-truth failure labels exist in the dataset; "defective" means the 2 largest capacitance losers per file, which introduces near-ties at the cutoff (e.g., `ES10 C2` at `-5.110%` vs. `ES10 C4` at `-5.094%`, a `0.016` pp gap).
- **Very small sample size:** $n = 24$ parts with only $6$ positive examples means a single part changes escape rate by `16.7` percentage points.
- **Not statistically established:** The 2,000-permutation label-shuffle test (stratified by file, rows sorted canonically, seed 0) gives $p = 0.156$ (observed `0.466` PR-AUC is below the shuffle 95th percentile `0.609`). The apparent advantage of the Logistic Regression drift model is **suggestive, not statistically established**.
