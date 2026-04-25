# The (KNP-)EMI model and its FEM discretization

This is our working reference for the math we're discretizing. Cite when in doubt; update when we change something.

> **Status (2026-04-25):** This doc currently describes pure EMI (V_i, V_e only). We have decided to go with **KNP-EMI** (adds per-ion drift-diffusion concentration fields in both domains, coupled to the potential via the Nernst-Planck flux). The plan is to **adopt the formulation used in `hherlyng/knp-emi-cgx`** rather than re-derive it from scratch. This doc will be updated to mirror their formulation once we've vendored the code (task #11). Until then, treat the math below as the *pure-EMI subset* — correct for the limit where concentrations are static (which is what NEURON does by default).

## Domains

- **Ω_i** — intracellular domain (the cell interior, possibly multi-section)
- **Ω_e** — extracellular domain (a bounding volume around the cell, with the cell removed)
- **Γ** — the membrane: the shared interface between Ω_i and Ω_e (∂Ω_i ∩ ∂Ω_e)
- **∂Ω_e^outer** — the outer boundary of the extracellular domain (the bounding box face)

## Unknowns

- u_i : Ω_i → ℝ — intracellular potential [mV]
- u_e : Ω_e → ℝ — extracellular potential [mV]
- v   : Γ → ℝ   — membrane potential (defined on the interface), v = u_i − u_e on Γ
- s   : Γ → ℝ^k — channel state variables (e.g. m, h, n for HH); per-channel ODEs

## Governing equations

In the bulk, both domains are passive Ohmic conductors (no charge accumulation):

  ∇·(σ_i ∇u_i) = 0   in Ω_i
  ∇·(σ_e ∇u_e) = 0   in Ω_e

with σ_i, σ_e the cytoplasmic and extracellular conductivities [S/m]. (Typical values: σ_i ≈ 1.0 S/m, σ_e ≈ 0.3 S/m.)

On the membrane Γ, the current that leaves Ω_i must equal the current that enters Ω_e (continuity of normal current), and that current equals the membrane current density I_m:

  −σ_i ∇u_i · n_i = I_m         on Γ
  −σ_e ∇u_e · n_e = I_m         on Γ          (with n_e = −n_i)

The membrane current density has a capacitive part and an ionic part:

  I_m = C_m ∂v/∂t + I_ion(v, s)

with C_m the specific membrane capacitance [F/m²] (≈ 0.01 F/m² = 1 µF/cm²) and I_ion the sum of ionic channel currents. For a passive membrane: I_ion = g_L (v − E_L). For HH: I_ion = g_Na m³h(v − E_Na) + g_K n⁴(v − E_K) + g_L(v − E_L).

The channel states obey ODEs on Γ:

  ∂s/∂t = f(v, s)               on Γ

Boundary conditions:

- ∂Ω_e^outer: grounded, u_e = 0 (Dirichlet). Eventually we may want a far-field / open-boundary condition, but grounded box is fine for v0 if the box is large enough.
- IClamp / current injection: a Neumann condition on a piece of ∂Ω_i (e.g. one end of the cylinder), or a body source term in Ω_i for distributed injection.

## Time discretization

Operator-split, mirroring NEURON's staggered scheme. At step n → n+1:

1. **Channel ODE update** (explicit, on Γ, using v^n):
       s^{n+1} = s^n + Δt · f(v^n, s^n)        (Forward Euler — sufficient for v0; later: Rush–Larsen for HH-like channels.)

2. **Compute I_ion at v^n with s^{n+1}**:
       I_ion^{n+½} = I_ion(v^n, s^{n+1})

3. **Implicit FEM solve for u_i^{n+1}, u_e^{n+1}** with the membrane condition discretized as
       I_m^{n+½} = C_m (v^{n+1} − v^n)/Δt + I_ion^{n+½}
   
   Substituting v^{n+1} = u_i^{n+1} − u_e^{n+1} on Γ gives a linear system in (u_i, u_e).

This is **semi-implicit Crank–Nicolson-ish** — fully implicit on the linear membrane capacitance and FEM solve, explicit on the (nonlinear) channel currents. NEURON does essentially this with a Hines matrix for the cable equation; we do it with a coupled-domain FEM matrix.

## Weak form

Test functions: ψ_i ∈ H¹(Ω_i), ψ_e ∈ H¹(Ω_e) with ψ_e = 0 on ∂Ω_e^outer.

Multiply each bulk PDE by its test function, integrate, integrate by parts, and substitute the membrane BC:

  ∫_{Ω_i} σ_i ∇u_i · ∇ψ_i dx − ∫_Γ I_m ψ_i ds = 0

  ∫_{Ω_e} σ_e ∇u_e · ∇ψ_e dx + ∫_Γ I_m ψ_e ds = 0

(Sign flips because the outward normal on Γ from Ω_e is −n_i.)

Substituting I_m = C_m (v^{n+1} − v^n)/Δt + I_ion^{n+½} and v^{n+1} = u_i^{n+1} − u_e^{n+1}:

For each step, find (u_i, u_e) ∈ V_i × V_e such that for all (ψ_i, ψ_e):

  a((u_i, u_e), (ψ_i, ψ_e)) = L(ψ_i, ψ_e)

where

  a((u_i, u_e), (ψ_i, ψ_e)) =
       ∫_{Ω_i} σ_i ∇u_i · ∇ψ_i dx
     + ∫_{Ω_e} σ_e ∇u_e · ∇ψ_e dx
     + (C_m / Δt) ∫_Γ (u_i − u_e)(ψ_i − ψ_e) ds

  L(ψ_i, ψ_e) =
       (C_m / Δt) ∫_Γ v^n (ψ_i − ψ_e) ds
     − ∫_Γ I_ion^{n+½} (ψ_i − ψ_e) ds
     + (current injection terms)

The membrane interface integral couples u_i and u_e — that's the heart of EMI. Implementation note: we'll set this up with a `submesh` or a mixed-dimensional approach in dolfinx; the interface measure ds_Γ is over the internal facets that separate the two domain tags.

## Mesh structure for FEniCSx

We need a single tet mesh of Ω = Ω_i ∪ Ω_e, with:

- A `cell_tags` MeshTags marking each tet as 1 (intracellular) or 2 (extracellular).
- A `facet_tags` MeshTags marking the membrane facets (the shared faces between the two cell-tag regions) as 3, the outer extracellular box faces as 4, and the IClamp/injection face on the intracellular boundary as 5.

Gmsh produces this naturally if we define the cell volume as one Physical Volume and the surrounding box (with the cell removed via boolean difference) as another. The membrane comes out as a Physical Surface tag.

For the cylinder in M1 specifically: a finite-length cylinder of radius R inside an axis-aligned box [-Lx, Lx]³ with R << Lx. Two physical volumes, one physical surface for the cylinder lateral surface (membrane) plus its end caps (which serve as IClamp injection faces).

## Channel state storage

Channel states s live on Γ. Practically:

- One DG-0 (cellwise constant) function on the membrane facets per state variable. Updates are pointwise (no spatial derivatives), so we just hold a numpy array of length (#membrane facets) × (#state vars) per channel, indexed by membrane facet ID.
- Or: store on a CG-1 function on a submesh of Γ. Simpler bookkeeping, but membrane currents are then continuous across membrane facet boundaries. For HH at v0 this is fine.

We'll start with the CG-1-on-submesh approach; revisit if it causes issues.

## Units

We'll use SI internally (volts, meters, amps, seconds, F/m², S/m) and convert to NEURON's millivolts/microns/milliseconds/etc. at the API boundary in the `h` shim. Lower internal-cognitive-load.

## References we should compare against

- Tveito, Mardal, Rognes (eds.), *Modeling Excitable Tissue: The EMI Framework* (2021) — book-length treatment of the EMI model with FEniCS examples.
- Buccino, Kuchta, Jaeger, Ness, Berthet, Mardal, Cauwenberghs, Einevoll (2021), *How does the presence of neural probes affect extracellular potentials?* — uses a 3D EMI-style approach for extracellular probe simulation.
- The biorxiv paper at https://www.biorxiv.org/content/10.1101/727974v1.full (linked by the user) — for benchmark hierarchy.
