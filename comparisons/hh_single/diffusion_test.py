"""Is the slow V_e shift after a spike an ion-diffusion potential?

``--run [SCENARIO]`` repeats hh_single (or another scenario) with every ion
given the same extracellular diffusion coefficient, chosen to keep the ECS conductivity unchanged, so
concentration gradients can't make a voltage (writes trace_*.equalD.npz).
Without it, plots V_e near the membrane from the saved traces.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(scenario="hh_single"):
    sys.path.insert(0, str(HERE.parent))
    import dolfinx
    import CGx.KNPEMI.KNPEMIx_problem as knpemi

    setup = knpemi.ProblemKNPEMI.setup_variational_form

    # Patched here, not at construction: axial_conductivity_scale replaces De
    # in between, which silently undid an earlier version of this test.
    def equal_d(self, *args, **kwargs):
        w = [float(i["z"].value) ** 2 * float(i["ke_init"].value) for i in self.ion_list]
        d = sum(a * float(i["De"].value) for a, i in zip(w, self.ion_list)) / sum(w)
        for i in self.ion_list:
            i["De"] = dolfinx.fem.Constant(self.mesh, dolfinx.default_scalar_type(d))
        print(f"[equal diffusion] De = {d:.3e} m²/s for all ions", flush=True)
        return setup(self, *args, **kwargs)

    knpemi.ProblemKNPEMI.setup_variational_form = equal_d
    import runner
    runner.main(scenario, tag="equalD")


def plot():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = {k: np.load(HERE / f"trace_{k}.npz") for k in ("neuron", "fem", "fem.equalD")}
    r = np.linalg.norm(z["fem"]["probes_um"][0][:2])  # the cell lies along z
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, label, color, ls in (
            ("neuron", "NEURON, line-source", "tab:blue", "-"),
            ("fem", "FEM", "tab:red", "-"),
            ("fem.equalD", "FEM, equal ion diffusion outside the cell", "black", "--")):
        t, v = z[k]["t_ms"], z[k]["v_e_uV"]
        ax.plot(t, v[0] if v.shape[-1] == len(t) else v[:, 0], ls, color=color, lw=1.8, label=label)
    ax.set(xlabel="t (ms)", ylabel="V_e (µV)", xlim=(5, 30),
           title=f"hh_single: V_e at the probe nearest the membrane (r = {r:.0f} µm)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "diffusion_test.png", dpi=130)


if __name__ == "__main__":
    if "--run" in sys.argv:
        run(*sys.argv[sys.argv.index("--run") + 1:])
    else:
        plot()
