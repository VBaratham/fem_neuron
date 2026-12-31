"""Plot how the ion-diffusion shift in V_e grows over a spike train.

Reads trace_{neuron,fem}.npz from ``runner.py hh_train``. The compartment has
no net membrane current between pulses, so the line-source V_e is zero there.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RADIUS_UM = 25.0


def main():
    n, f = (np.load(HERE / f"trace_{b}.npz") for b in ("neuron", "fem"))
    t = f["t_ms"]
    ve = {k: z["v_e_uV"] if z["v_e_uV"].shape[-1] == len(t) else z["v_e_uV"].T
          for k, z in (("neuron", n), ("fem", f))}
    dist = np.hypot(*f["probes_um"][:, :2].T) - RADIUS_UM

    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 2]})
    a.plot(t, n["v_mV"], color="tab:blue", lw=1.8, label="NEURON")
    a.plot(t, f["v_mV"], "--", color="tab:red", lw=1.8, label="FEM")
    a.set_ylabel("V_m (mV)")
    a.legend(frameon=False, loc="upper right", ncols=2)
    a.set_title("hh_train: V_e left behind by each spike adds up")
    pick = [0, 1, 3, 5]
    for i, c in zip(pick, plt.cm.Reds(np.linspace(0.95, 0.4, len(pick)))):
        b.plot(t, ve["fem"][i], color=c, lw=1.8, label=f"FEM, {dist[i]:.0f} µm from the membrane")
    b.plot(t, ve["neuron"][0], color="tab:blue", lw=1.2,
           label=f"NEURON, line-source, {dist[0]:.0f} µm")
    b.set(xlabel="t (ms)", ylabel="V_e (µV)", ylim=(-1.25, 0.6), xlim=(0, t[-1]))
    b.legend(frameon=False, loc="lower left", fontsize=9)
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "buildup.png", dpi=130)


if __name__ == "__main__":
    main()
