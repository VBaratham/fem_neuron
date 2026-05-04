"""Deep variable-by-variable comparison plot for the M&S j7 DIAG run.

Loads ``trace_neuron.npz`` and ``trace_fem.npz`` and overlays:
  * V_m at iseg(0.5), hill(0.5), soma(0.5) — both backends
  * NEURON channel currents + gates at iseg / soma
  * FEM-side codegen mech state at sample_dofs (when present)
  * Concentrations from FEM at sample_dofs (when present)

Usage::
    python comparisons/ms_j7/diag_compare.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent

# Order Vector.record(seg._ref_v) was called in scenario.run()
SAMPLE_LABELS = ("iseg", "soma", "hill")


def main():
    n = np.load(HERE / "trace_neuron.npz", allow_pickle=False)
    f = np.load(HERE / "trace_fem.npz", allow_pickle=False)

    t_n = n["t_ms"]
    t_f = f["t_ms"]

    fig = plt.figure(figsize=(14, 16))
    gs = fig.add_gridspec(6, 2, height_ratios=[1.4]*6, hspace=0.45, wspace=0.30)

    # ---- V_m at iseg / hill / soma (both backends) ----------------------
    sites = [
        ("iseg(0.5)", "v_mV",      "v_mV",      0, 0),
        ("hill(0.5)", "v_hill_mV", "v_hill_mV", 0, 1),
        ("soma(0.5)", "v_soma_mV", "v_soma_mV", 1, 0),
    ]
    for label, key_n, key_f, row, col in sites:
        ax = fig.add_subplot(gs[row, col])
        ax.plot(t_n, n[key_n], lw=1.4, color="C0", label="NEURON")
        if key_f in f.files:
            ax.plot(t_f, f[key_f], lw=1.4, color="C3", linestyle="--", label="FEM")
        ax.set_title(f"V_m at {label}")
        ax.set_xlabel("t (ms)")
        ax.set_ylabel("V_m (mV)")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.3)

    # ---- Na gates at iseg, both backends if FEM has them ----------------
    ax = fig.add_subplot(gs[1, 1])
    if "m_na_iseg" in n.files:
        ax.plot(t_n, n["m_na_iseg"], lw=1.4, color="C0", label="NEURON m_na")
        ax.plot(t_n, n["h_na_iseg"], lw=1.4, color="C2", label="NEURON h_na")
    if "fem_na_m_xt" in f.files:
        m_na_iseg = f["fem_na_m_xt"][0]   # 0 = iseg
        h_na_iseg = f["fem_na_h_xt"][0]
        ax.plot(t_f, m_na_iseg, lw=1.2, color="C0", linestyle="--",
                label="FEM m_na")
        ax.plot(t_f, h_na_iseg, lw=1.2, color="C2", linestyle="--",
                label="FEM h_na")
    ax.set_title("Na gates at iseg(0.5)")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("gate")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    # ---- m³h product at iseg --------------------------------------------
    ax = fig.add_subplot(gs[2, 0])
    if "m_na_iseg" in n.files:
        m3h_n = n["m_na_iseg"] ** 3 * n["h_na_iseg"]
        ax.plot(t_n, m3h_n, lw=1.4, color="C0", label="NEURON m³h")
    if "fem_na_m_xt" in f.files:
        m_na = f["fem_na_m_xt"][0]
        h_na = f["fem_na_h_xt"][0]
        ax.plot(t_f, m_na**3 * h_na, lw=1.2, color="C0", linestyle="--",
                label="FEM m³h")
    ax.set_title("Na regen product m³h at iseg(0.5)")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("m³h")
    ax.set_yscale("log")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # ---- Kv n at iseg ----------------------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    if "n_kv_iseg" in n.files:
        ax.plot(t_n, n["n_kv_iseg"], lw=1.4, color="C0", label="NEURON n_kv")
    if "fem_kv_n_xt" in f.files:
        ax.plot(t_f, f["fem_kv_n_xt"][0], lw=1.2, color="C0", linestyle="--",
                label="FEM n_kv")
    ax.set_title("Kv gate at iseg(0.5)")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("n")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    # ---- Soma channel currents (NEURON) ---------------------------------
    ax = fig.add_subplot(gs[3, 0])
    for key, label, color in [
        ("ina_soma", "ina", "C0"),
        ("ik_iseg",  "ik (iseg)",  "C2"),
        ("ica_soma", "ica", "C1"),
    ]:
        if key in n.files:
            ax.plot(t_n, n[key], lw=1.2, color=color, label=label)
    ax.set_title("NEURON ionic currents")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("current (mA/cm²)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    # ---- FEM ina at sample positions (if available) ---------------------
    ax = fig.add_subplot(gs[3, 1])
    if "fem__ina_xt" in f.files:
        ina_xt = f["fem__ina_xt"]   # (n_samples, n_t+1)
        for i, lbl in enumerate(SAMPLE_LABELS):
            if i < ina_xt.shape[0]:
                ax.plot(t_f, ina_xt[i], lw=1.2, label=f"FEM ina @ {lbl}")
    elif "fem_ina_xt" in f.files:  # fallback alt key
        ina_xt = f["fem_ina_xt"]
        for i, lbl in enumerate(SAMPLE_LABELS):
            if i < ina_xt.shape[0]:
                ax.plot(t_f, ina_xt[i], lw=1.2, label=f"FEM ina @ {lbl}")
    ax.set_title("FEM stored ina at sample DOFs")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("ina (mA/cm²)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    # ---- cai at soma (NEURON + FEM) -------------------------------------
    ax = fig.add_subplot(gs[4, 0])
    if "cai_soma" in n.files:
        ax.plot(t_n, n["cai_soma"], lw=1.4, color="C0", label="NEURON cai @ soma")
    if "fem_cad_ca_xt" in f.files:
        cad_xt = f["fem_cad_ca_xt"]  # cad's stored ca state
        for i, lbl in enumerate(SAMPLE_LABELS):
            if i < cad_xt.shape[0]:
                ax.plot(t_f, cad_xt[i], lw=1.2, linestyle="--",
                        label=f"FEM cad_ca @ {lbl}")
    ax.set_title("[Ca]_i (cad-tracked)")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("[Ca]_i (mM)")
    ax.set_yscale("log")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3, which="both")

    # ---- FEM ICS Na concentration at sample positions -------------------
    ax = fig.add_subplot(gs[4, 1])
    if "fem_c_i_xt" in f.files:
        c_i = f["fem_c_i_xt"]   # (n_ions, n_samples, n_t+1)
        ion_names = list(f["fem_ion_names"]) if "fem_ion_names" in f.files else [f"ion{i}" for i in range(c_i.shape[0])]
        for k, name in enumerate(ion_names):
            for i, lbl in enumerate(SAMPLE_LABELS):
                if i < c_i.shape[1]:
                    ax.plot(t_f, c_i[k, i], lw=1.0,
                            label=f"{name}_i @ {lbl}", alpha=0.8)
    ax.set_title("FEM ICS [ion] at sample DOFs")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel("c (mol/m³)")
    ax.legend(loc="best", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # ---- NEURON per-segment V_m heatmap ---------------------------------
    ax = fig.add_subplot(gs[5, :])
    if "v_seg_mV" in n.files and "seg_endpoints_um" in n.files:
        v_seg = n["v_seg_mV"]
        endpts = n["seg_endpoints_um"]
        midpts = 0.5 * (endpts[:, 0, :] + endpts[:, 1, :])
        dists_um = np.linalg.norm(midpts, axis=1)
        order = np.argsort(dists_um)
        im = ax.imshow(
            v_seg[:, order].T,
            aspect="auto", origin="lower",
            extent=[t_n[0], t_n[-1], 0, len(order)],
            cmap="viridis",
        )
        ax.set_xlabel("t (ms)")
        ax.set_ylabel("segment idx (sorted by ‖xyz‖)")
        ax.set_title("NEURON per-segment V_m")
        plt.colorbar(im, ax=ax, label="V_m (mV)")

    fig.suptitle("M&S j7 DIAG2 — variable-by-variable comparison "
                 "(1.0 nA × 15 ms; ought to fire 1-2 APs)",
                 fontsize=13, fontweight="bold")
    out = HERE / "diag_compare.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
