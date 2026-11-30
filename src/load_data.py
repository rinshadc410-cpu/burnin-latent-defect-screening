"""Load and verify NASA electrolytic-capacitor EIS aging .mat files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

DEFAULT_DATA_DIR = Path("data/raw/capacitor/12. Capacitor Electrical Stress")
MAT_FILES = ("ES10.mat", "ES12.mat", "ES14.mat")


def _decode_matlab_chars(arr: np.ndarray) -> str:
    """Decode a MATLAB uint16/char array stored in HDF5 into a stripped string."""
    flat = np.asarray(arr).flatten()
    return "".join(chr(int(c)) for c in flat if int(c) != 0).strip()


def _select_first_valid_sweep(h5_file: h5py.File, data_cell_ref: h5py.Reference) -> np.ndarray:
    """Return the first non-empty 2D EIS sweep matrix in a record's Data cell."""
    cell = h5_file[data_cell_ref][()].flatten()
    for ref_obj in cell:
        arr = h5_file[ref_obj][()]
        if arr.ndim == 2 and arr.shape[0] >= 9 and np.any(arr[0] > 0):
            return arr
    raise ValueError("No valid 2D EIS sweep with positive frequencies found in record.")


def inspect_and_load_capacitor_series(
    data_dir: Path = DEFAULT_DATA_DIR,
    target_freq_hz: float = 100.0,
    verify: bool = True,
    rel_tol: float = 1e-5,
    phase_tol_deg: float = 1e-3,
) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, float]]:
    """Inspect .mat structure, verify EIS equations, and extract nearest-100 Hz Cs series in one pass."""
    summaries: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    max_rel_z = 0.0
    max_abs_phase_deg = 0.0
    max_rel_cs = 0.0
    checked_points = 0

    for fname in MAT_FILES:
        fpath = Path(data_dir) / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected .mat file: {fpath}")

        loadmat_status = "ok"
        try:
            loadmat(fpath, struct_as_record=False, squeeze_me=True)
        except NotImplementedError as exc:
            loadmat_status = f"NotImplementedError (MATLAB v7.3 HDF5): {exc}"

        top_name = fname.replace(".mat", "")
        with h5py.File(fpath, "r") as f:
            top_keys = list(f.keys())
            eis = f[top_name]["EIS_Data"]
            eis_keys = list(eis.keys())
            ref_tbl = eis["EIS_Reference_Table"]
            n_records = ref_tbl.shape[1]
            hours = [float(_decode_matlab_chars(f[ref_tbl[3, r]][()])) for r in range(n_records)]

            c1_meas = eis[f"{top_name}C1"]["EIS_Measurement"]
            col_arr = f[c1_meas["ColumNames"][0, 0]][()]
            col_names = [_decode_matlab_chars(col_arr[:, j]) for j in range(col_arr.shape[1])]
            first_sweep = _select_first_valid_sweep(f, c1_meas["Data"][0, 0])
            summaries.append(
                {
                    "file": fname,
                    "loadmat_status": loadmat_status,
                    "top_keys": top_keys,
                    "eis_children": eis_keys,
                    "reference_table_shape": ref_tbl.shape,
                    "reference_table_dtype": str(ref_tbl.dtype),
                    "measurement_keys": {k: (c1_meas[k].shape, str(c1_meas[k].dtype)) for k in c1_meas.keys()},
                    "column_names": col_names,
                    "first_sweep_shape": first_sweep.shape,
                    "first_sweep_dtype": str(first_sweep.dtype),
                }
            )

            for c_idx in range(1, 9):
                cap = f"C{c_idx}"
                data_ds = eis[f"{top_name}{cap}"]["EIS_Measurement"]["Data"]
                for rec in range(n_records):
                    sweep = _select_first_valid_sweep(f, data_ds[rec, 0])
                    freq = sweep[0]
                    re_z = sweep[1]
                    neg_im_z = sweep[2]  # column label is '-Im(Z)/Ohm'
                    mag_z = sweep[3]
                    phase_z = sweep[4]
                    cs_uF = sweep[8]
                    pos_idx = np.where(freq > 0)[0]

                    if verify:
                        z_calc = np.sqrt(re_z[pos_idx] ** 2 + neg_im_z[pos_idx] ** 2)
                        rel_z = float(np.max(np.abs(mag_z[pos_idx] - z_calc) / np.maximum(np.abs(mag_z[pos_idx]), 1e-12)))
                        max_rel_z = max(max_rel_z, rel_z)

                        phase_calc = np.degrees(np.arctan2(-neg_im_z[pos_idx], re_z[pos_idx]))
                        phase_diff = np.abs((phase_z[pos_idx] - phase_calc + 180.0) % 360.0 - 180.0)
                        max_abs_phase_deg = max(max_abs_phase_deg, float(np.max(phase_diff)))

                        cap_mask = (cs_uF[pos_idx] > 0) & (np.abs(neg_im_z[pos_idx]) > 1e-12)
                        if np.any(cap_mask):
                            idx_c = pos_idx[cap_mask]
                            cs_calc = 1e6 / (2.0 * np.pi * freq[idx_c] * np.abs(neg_im_z[idx_c]))
                            rel_cs = float(np.max(np.abs(cs_uF[idx_c] - cs_calc) / np.maximum(np.abs(cs_uF[idx_c]), 1e-12)))
                            max_rel_cs = max(max_rel_cs, rel_cs)

                        checked_points += int(len(pos_idx))

                    best_idx = pos_idx[int(np.argmin(np.abs(freq[pos_idx] - target_freq_hz)))]
                    rows.append(
                        {
                            "file": top_name,
                            "cap": cap,
                            "record": rec,
                            "hours": hours[rec],
                            "freq_hz": float(freq[best_idx]),
                            "cs_uF": float(cs_uF[best_idx]),
                        }
                    )

    if verify and (max_rel_z > rel_tol or max_abs_phase_deg > phase_tol_deg or max_rel_cs > rel_tol):
        raise ValueError(
            "EIS verification failed: "
            f"max_rel_z={max_rel_z:.3e}, max_abs_phase_deg={max_abs_phase_deg:.3e}, max_rel_cs={max_rel_cs:.3e}"
        )

    verification = {
        "checked_points": float(checked_points),
        "max_rel_z": max_rel_z,
        "max_abs_phase_deg": max_abs_phase_deg,
        "max_rel_cs": max_rel_cs,
    }
    return pd.DataFrame(rows), summaries, verification
