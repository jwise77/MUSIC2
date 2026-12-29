# Genetic Modifications in MUSIC2

MUSIC2 implements **genetic modifications (GM)** for cosmological initial conditions on both unigrid and multi-level zoom hierarchies, following the framework of [Roth, Pontzen & Peiris (2016)](https://arxiv.org/abs/1504.07250), [Rey & Pontzen (2018)](https://arxiv.org/abs/1706.04615), and [Stopyra et al. (2020)](https://arxiv.org/abs/2006.01841).

Genetic modifications alter targeted physical properties of a selected Lagrangian region (such as a dark matter halo identified in an unmodified baseline simulation) while making the **minimum-$\Delta\chi^2$ change** to the underlying Gaussian random field under the $\Lambda$CDM prior. This enables controlled causal experiments in galaxy and halo formation (e.g., varying a halo's final mass, bulk infall velocity, angular momentum, or merger history at fixed mass) while keeping the surrounding large-scale environment intact.

---

## How It Works in MUSIC2

1. **White-Noise Level Integration**: Genetic modifications operate directly on MUSIC2's multi-level white-noise hierarchy (`levelmin_TF .. levelmax`) immediately after white-noise generation (`[random] generator = MUSIC`), before density convolution and perturbation theory.
2. **Exact Multi-Level Adjoint**: On zoom simulations, MUSIC2 blends coarse and fine white-noise grids via quadrature-mirror Meyer scaling functions and blends coarse and fine densities via `fft_interpolate`. MUSIC2 constructs the exact reverse-mode adjoint of this forward multi-level splicing chain so that:
   - Linear constraints are satisfied simultaneously across all levels via Modified Gram-Schmidt orthonormalization in independent white-noise space.
   - Coarse-to-fine white-noise consistency is preserved across `fft_interpolate`'s blending band without double-counting modes.
   - Total $\Delta\chi^2$ is computed exactly for both linear and quadratic steps.
3. **Automatic Downstream Compatibility**: Because the shared primordial white-noise field is modified prior to `GenerateDensityHierarchy`, **1LPT, 2LPT, distinct CDM and baryon transfer functions, `patch_lowk_correction`, and all MUSIC2 output plugins** (Enzo, Pasta, Gadget, RAMSES/grafic2, Arepo, SWIFT, etc.) inherit the modified field automatically.

> **Current requirements & notes:**
> - Genetic modifications require `[random] generator = MUSIC` (the default). Using `[random] generator = PANPHASIA` or `[setup] WhiteNoiseOnly = yes` with `[genetic] enabled = yes` raises a descriptive error.
> - When `[random] disk_cached = yes` (default for `MUSIC`), modified white-noise fields are persisted directly to `wnoise_%04d.bin` so `[random] restart = yes` reloads the modified hierarchy cleanly without holding all levels in RAM.
> - Combining `[setup] zero_zoom_velocity = yes` with `vx`/`vy`/`vz` modifications logs a warning because MUSIC2 subtracts the finest-grid mean velocity after genetic modification.

---

## Supported Observables & Units

| Quantity (`mod[i].quantity`) | Order | Physical Definition | Units |
| :--- | :--- | :--- | :--- |
| `overdensity` (alias `delta`) | Linear | Mean linear overdensity $\langle \delta \rangle$ over flagged cells | Dimensionless at $z_{\rm start}$ (or linearly extrapolated to $z=0$ when `linear_z0 = yes`) |
| `potential` (alias `phi`) | Linear | Mean dimensionless Newtonian potential $\langle \Phi / c^2 \rangle$, where $\Phi(\mathbf{k})/c^2 = -\frac{3}{2}\Omega_{m,0} a_{\rm start}^{-1} (H_0/(h c))^2 \delta(\mathbf{k}) / k^2$ | Dimensionless ($\Phi / c^2$) at $z_{\rm start}$ |
| `vx`, `vy`, `vz` | Linear | Mean linear 1LPT peculiar velocity component $\langle v_d \rangle$ evaluated via direct per-axis spectral operators $v_d(\mathbf{k}) = +i k_d v_{\rm fact}\,\theta(\mathbf{k})/k^2$ (using distinct velocity transfer functions $\theta_*$ and `tf_velocity_units()` scaling when provided by the transfer plugin) | $\mathrm{km\,s^{-1}}$ at $z_{\rm start}$ |
| `Lx`, `Ly`, `Lz` | Linear | Mean specific Lagrangian angular momentum $\langle [(\mathbf{q} - \bar{\mathbf{q}}) \times \mathbf{v}_{\rm 1LPT}]_d \rangle$ with exact periodic-unwrapped arithmetic centroid $\bar{\mathbf{q}}$ | $h^{-1}\,\mathrm{Mpc}\cdot\mathrm{km\,s^{-1}}$ at $z_{\rm start}$ |
| `variance` | Quadratic | High-pass-filtered variance $\langle (\delta_{\rm HP} - \bar{\delta}_{\rm HP})^2 \rangle$ over flagged cells with Fermi filter $H(k) = (1 + \exp(-(k - k_{\rm cut}) / (0.1\,k_{\rm cut})))^{-1}$, $k_{\rm cut} = 2\pi / R_{\rm filter}$ | Dimensionless at $z_{\rm start}$ (or scaled by $[D_+(0)/D_+(z_{\rm start})]^2$ when `linear_z0 = yes`) |

All `relative` targets (e.g., `1.2` = 120% of the unmodified value, or `1.0` = hold fixed) are redshift-independent.

---

## Configuration Reference (`[genetic]`)

### Global Settings

| Key | Default | Description |
| :--- | :--- | :--- |
| `enabled` | `no` | Master switch to activate genetic modifications. |
| `dry_run` | `no` | If `yes`, loads white noise, evaluates/applies modifications, prints the full before/after and $\Delta\chi^2$ report, and exits cleanly before Poisson/LPT solves or IC file output. |
| `units` | `default` | Spatial unit convention: `default` (centers & `point_file` coordinates in fractional box units `[0, 1)`; radii, semi-axes, cube extents, and `filtering_scale` in comoving $h^{-1}\,\mathrm{Mpc}$), `box` (all in `[0, 1)`), or `Mpc_h` (all in $h^{-1}\,\mathrm{Mpc}$). |
| `linear_z0` | `no` | If `yes`, scales `overdensity` by $D_+(z=0)/D_+(z_{\rm start})$ and `variance` by $[D_+(z=0)/D_+(z_{\rm start})]^2$ so absolute targets can be specified in familiar linearly extrapolated $z=0$ units (e.g., spherical collapse $\delta_c \approx 1.686$). |
| `species` | `auto` | Transfer function used to evaluate linear/quadratic observables: `auto` (`delta_cdm` when `baryons = yes` with a distinct transfer function, else `delta_matter`), `matter`, `cdm`, or `baryon`. |
| `variance_steps` | `10` | Initial number of iterative linear-tangent steps for quadratic `variance` modifications (Rey & Pontzen 2018). |
| `variance_precision` | `0.001` | Target relative accuracy on `variance` (0.1%). If the pilot run exceeds this tolerance, MUSIC2 automatically increases the step count (up to 200). |
| `calculate` | *(empty)* | Comma-separated list of extra read-only diagnostics printed before and after modification, formatted as `quantity@region` or `variance(scale)@region` (e.g., `overdensity@halo, Lz@halo, variance(0.5)@halo`). |

### Named Region Definitions (`region[<name>].*`)

Multiple modifications can reference the same named region `<name>`:

| Key | Applies To | Description |
| :--- | :--- | :--- |
| `region[<name>].type` | All | `sphere`, `ellipsoid`, `cube` (alias `box`), `nearest`, or `point_file`. |
| `region[<name>].center` | `sphere`, `ellipsoid`, `cube`, `nearest` | 3D center `x, y, z` in unshifted box `[0, 1)` (or $h^{-1}\,\mathrm{Mpc}$ if `units = Mpc_h`). Periodic wrapping and MUSIC2's automatic domain shift (`shift_x/y/z`) are handled internally. |
| `region[<name>].radius` | `sphere` | Sphere radius ($h^{-1}\,\mathrm{Mpc}$ by default). |
| `region[<name>].semi_axes` | `ellipsoid` | Semi-axes `a, b, c` along $(x, y, z)$ ($h^{-1}\,\mathrm{Mpc}$ by default). |
| `region[<name>].side` / `extent` | `cube` | Cube side length `L` or rectangular box extents `Lx, Ly, Lz` ($h^{-1}\,\mathrm{Mpc}$ by default). |
| `region[<name>].file` | `point_file` | Path to ASCII point file in MUSIC2's 3-column `(x y z)` or 6-column `(x y z vx vy vz)` format (identical to `[setup] region_point_file`). |
| `region[<name>].mode` | `point_file` | `cells` (default: flag exact grid cells occupied by the listed points) or `convex_hull` (flag all interior cells inside the 3D convex hull of the points). |
| `region[<name>].point_shift` | `point_file` | Optional integer shift `sx, sy, sz` to unapply from a previous zoom run (requires `point_levelmin`, matching `[setup] region_point_shift`). |
| `region[<name>].point_levelmin` | `point_file` | Coarse level associated with `point_shift`. |
| `region[<name>].expand_cells` | All | Optional non-negative integer number of 26-neighbor morphological dilation layers applied to the flagged cell mask. |

### Modification Entries (`mod[0]`, `mod[1]`, ...)

Modifications use non-negative integer indices (`mod[0]`, `mod[1]`, ..., including non-contiguous indices if an entry is commented out) and are enforced **simultaneously**. Unknown or misspelled keys in `[genetic]` raise a descriptive error:

| Key | Required | Description |
| :--- | :--- | :--- |
| `mod[i].region` | Yes | Name `<name>` of a defined `region[<name>]`. |
| `mod[i].quantity` | Yes | `overdensity`, `potential`, `vx`, `vy`, `vz`, `Lx`, `Ly`, `Lz`, or `variance`. |
| `mod[i].type` | Yes | `relative` (multiplier on unmodified value; `1.0` holds the quantity fixed) or `absolute`. |
| `mod[i].target` | Yes | Target value (floating-point). |
| `mod[i].filtering_scale` | For `variance` | High-pass Fermi filter cutoff scale $R_{\rm filter}$ ($h^{-1}\,\mathrm{Mpc}$ by default). Must be larger than the finest cell spacing $\Delta x_{\rm fine}$ and should be smaller than the region extent. |

---

## Typical Workflow

### 1. Inspect an Unmodified Halo (`dry_run = yes`)

Run an unmodified cosmological simulation, trace the target halo's $z=0$ dark matter particles back to their initial Lagrangian positions (`halo_lagr.txt`), and run MUSIC2 with `dry_run = yes` and `calculate` (or tentative `mod[i]` entries) to inspect baseline values and $\Delta\chi^2$ without writing IC files:

```ini
[genetic]
enabled            = yes
dry_run            = yes
linear_z0          = yes

region[halo].type  = point_file
region[halo].file  = halo_lagr.txt
region[halo].mode  = cells

region[env].type   = sphere
region[env].center = 0.50, 0.50, 0.50
region[env].radius = 5.0

calculate          = overdensity@halo, overdensity@env, Lz@halo, variance(0.5)@halo
```

### 2. Generate Modified Initial Conditions (`dry_run = no`)

Set `dry_run = no` and specify simultaneous constraints. For example, to increase a halo's merger-driving small-scale variance by 30% while holding its mean overdensity (mass) and surrounding 5 $h^{-1}\,\mathrm{Mpc}$ environment fixed:

```ini
[genetic]
enabled                = yes
dry_run                = no
variance_steps         = 10
variance_precision     = 0.001

region[halo].type      = point_file
region[halo].file      = halo_lagr.txt
region[halo].mode      = cells

region[env].type       = sphere
region[env].center     = 0.50, 0.50, 0.50
region[env].radius     = 5.0

mod[0].region          = halo
mod[0].quantity        = overdensity
mod[0].type            = relative
mod[0].target          = 1.0

mod[1].region          = env
mod[1].quantity        = overdensity
mod[1].type            = relative
mod[1].target          = 1.0

mod[2].region          = halo
mod[2].quantity        = variance
mod[2].type            = relative
mod[2].target          = 1.3
mod[2].filtering_scale = 0.5
```

### 3. Interpreting $\Delta\chi^2$

Check the logged `Delta chi^2 (total)` in the summary table:
- $\Delta\chi^2 \sim \mathcal{O}(1\text{--}10)$ indicates a statistically plausible modification well within the $\Lambda$CDM Gaussian ensemble.
- Very large $\Delta\chi^2 \gg 50$ indicates an unusually rare perturbation (for example, imposing conflicting constraints on overlapping regions or modifying a region close to a zoom patch edge).

---

## Testing

With CMake `ENABLE_TESTS=ON` (default), build and run both the C++ unit tests (`tests/test_genetic_unit.cc`) and the end-to-end MUSIC2 HDF5 verification suite (`tests/test_genetic_e2e.py`) via:

```bash
ctest --output-on-failure
```

---

## References & Attribution

If you use the genetic modification capabilities in MUSIC2 for published work, please cite the foundational methodology papers alongside the MUSIC code paper:

- **Hahn, O., & Abel, T. (2011)**, *Multi-scale initial conditions for cosmological simulations*, MNRAS, 415, 2101 ([arXiv:1103.6031](https://arxiv.org/abs/1103.6031))
- **Roth, N., Pontzen, A., & Peiris, H. V. (2016)**, *Genetically modified haloes: towards controlled experiments in $\Lambda$CDM galaxy formation*, MNRAS, 455, 974 ([arXiv:1504.07250](https://arxiv.org/abs/1504.07250))
- **Rey, M. P., & Pontzen, A. (2018)**, *Quadratic genetic modifications: a streamlined route to cosmological simulations with controlled merger history*, MNRAS, 474, 45 ([arXiv:1706.04615](https://arxiv.org/abs/1706.04615))
- **Stopyra, S., Pontzen, A., Peiris, H. V., Roth, N., & Rey, M. P. (2021)**, *GenetIC: a new initial conditions generator to support genetically modified zoom simulations*, ApJS, 252, 28 ([arXiv:2006.01841](https://arxiv.org/abs/2006.01841))
