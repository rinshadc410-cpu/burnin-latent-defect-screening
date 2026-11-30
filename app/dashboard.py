import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

HERE = Path(__file__).parent
parts = pd.read_csv(HERE / "part_scores.csv")
series = pd.read_csv(HERE / "cap_series.csv")
with open(HERE / "meta.json", encoding="utf-8") as fh:
    meta = json.load(fh)
window_end = meta["window_end_h"]

st.set_page_config(page_title="Burn-in screening", layout="wide")
st.title("Latent defect screening on capacitor aging data")
st.info(
    "Stand-in data: NASA electrolytic capacitor accelerated-aging tests (ES10, ES12, ES14), not factory burn-in. "
    "'Defective' means one of the 2 largest capacitance losses within its stress file (6 of 24 parts). "
    f"A 2,000-shuffle label-permutation test gave p = {meta['perm_share']:.3f}, so results are indicative only."
)

y = parts["defective"].to_numpy()
static = parts["static"].to_numpy()
drift = parts["logreg"].to_numpy()

def rates(score, thr):
    reject = score > thr
    return reject[y == 0].mean(), (~reject[y == 1]).mean(), reject

matched = float(np.ceil(np.sort(drift[y == 0])[::-1][2] * 1000) / 1000)
thr_drift = st.sidebar.slider("Drift-score threshold (reject if above)", 0.0, 1.0, matched, 0.001)
thr_static = st.sidebar.slider("Static limit (std devs from group mean)", 1.0, 5.0, 3.0, 0.1)

frr_s, esc_s, rej_s = rates(static, thr_static)
frr_d, esc_d, rej_d = rates(drift, thr_drift)

st.subheader("Metrics (leave-one-out scores)")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Static limit (baseline)**")
    st.metric("Escape rate", f"{esc_s:.1%}")
    st.metric("False reject rate", f"{frr_s:.1%}")
    st.metric("PR-AUC", f"{average_precision_score(y, static):.3f}")
with c2:
    st.markdown("**Drift model (logistic regression)**")
    st.metric("Escape rate", f"{esc_d:.1%}")
    st.metric("False reject rate", f"{frr_d:.1%}")
    st.metric("PR-AUC", f"{average_precision_score(y, drift):.3f}")
st.caption(f"Random-guess PR-AUC = {y.mean():.2f}. With 6 defective parts, one part changes escape rate by 16.7 points.")

table = parts[["file", "cap", "loss_pct", "defective", "static", "logreg"]].copy()
table["static decision"] = np.where(rej_s, "REJECT", "PASS")
table["drift decision"] = np.where(rej_d, "REJECT", "PASS")
table = table.rename(columns={"loss_pct": "whole-test loss %", "static": "static score", "logreg": "drift score"})

st.subheader("Parts")
st.dataframe(table.sort_values("drift score", ascending=False).round(3), hide_index=True)

st.subheader("Drift trace")
labels = (parts["file"] + " " + parts["cap"]).tolist()
choice = st.selectbox("Part", labels, index=labels.index("ES12 C7") if "ES12 C7" in labels else 0)
file, cap = choice.split()
g = series[(series["file"] == file) & (series["cap"] == cap)].sort_values("record")
win = g[g["hours"] <= window_end]
others = parts[(parts["file"] == file) & (parts["cap"] != cap)]["last_window_cs_uF"]
lo = others.mean() - thr_static * others.std(ddof=0)
hi = others.mean() + thr_static * others.std(ddof=0)

fig, ax = plt.subplots(figsize=(8, 4))
if st.checkbox("Show the whole test (not used for the screening decision)"):
    ax.plot(g["hours"], g["cs_uF"], color="lightgray", marker=".", label="whole test")
    ax.axvline(window_end, color="gray", linestyle=":")
ax.plot(win["hours"], win["cs_uF"], marker=".", label="burn-in window")
ax.axhline(lo, color="red", linestyle="--", label="static limit (other parts in file)")
ax.axhline(hi, color="red", linestyle="--")
ax.set_xlabel("Elapsed hours")
ax.set_ylabel("Capacitance at 100 Hz (uF)")
ax.grid(True)
ax.legend()
st.pyplot(fig)
plt.close(fig)

row = table[(table["file"] == file) & (table["cap"] == cap)].iloc[0]
st.write(
    f"**Drift score:** {row['drift score']:.3f} -> **{row['drift decision']}** | "
    f"**Static limit:** {row['static decision']} | labelled defective: {'yes' if row['defective'] == 1 else 'no'}"
)
