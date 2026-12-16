# cosmosis_weyl_cmblensing

CosmoSiS modules for measuring the evolution of the Weyl potential from the cross-correlation of galaxy clustering with CMB lensing, as used in

> N. Grimm, L. Harscouet & D. Alonso (2026), *Measurement of the Weyl potential from the cross correlation of tomographic galaxy samples and CMB lensing*, arXiv:2612.XXXXX (TBA)

The method follows Tutusaus et al. (2024, [arXiv:2312.06434](https://arxiv.org/abs/2312.06434)), which measured the Weyl potential from DES Y3 galaxy clustering and galaxy-galaxy lensing. Their modules ([cosmosis_weyl](https://github.com/itutusaus/cosmosis_weyl)) have been adapted here to galaxy clustering × CMB lensing. This repository adds:

- modules for the scale-dependent (A) and constant (N) nuisance terms per redshift bin;
- a version of the CosmoSiS SACC likelihood that marginalises over these nuisance terms analytically;
- a modified interface to the HMcode2020 emulator.

## Contents

| File | Origin | Description |
|---|---|---|
| `Custom_CosmoSIS_modules/effective_pk_GGL.py` | cosmosis_weyl, minor changes | Effective non-linear spectrum for galaxy × lensing, with Ĵ(z) factored out. The name is kept from the original; it is used here for galaxy × CMB lensing. |
| `Custom_CosmoSIS_modules/effective_pk_GC.py` | cosmosis_weyl, minor changes | Effective spectra for galaxy clustering, with b̂(z) factored out. |
| `Custom_CosmoSIS_modules/effective_pk_GGL_2.py`, `effective_pk_GC_2.py` | new | The same spectra multiplied by (k/k_pivot)², k_pivot = 0.15 Mpc⁻¹. They produce the templates for the A nuisance terms. |
| `Custom_CosmoSIS_modules/b_bin_bias_CMBlens.py` | cosmosis_weyl, adapted | Applies b̂ᵢ to C_gg (b̂ᵢb̂ⱼ) and C_gκ (b̂ᵢ). |
| `Custom_CosmoSIS_modules/J_bin_bias_CMBlens.py` | cosmosis_weyl, adapted | Applies Ĵᵢ to C_gκ. |
| `Custom_CosmoSIS_modules/A_bin_bias_CMBlens.py` | new | Adds Aᵢ × (k²-template C_ℓ). Only for explicit sampling of the nuisance parameters. |
| `Custom_CosmoSIS_modules/N_bin_bias_CMBlens.py` | new | Adds a constant Nᵢ to C_ℓ. Only for explicit sampling of the nuisance parameters. |
| `Custom_CosmoSIS_modules/project_2d.py` | identical to cosmosis_weyl | CosmoSiS `project_2d.py` (June 2023), with the linear growth set to 1 in the non-Limber integral. |
| `Marginalized_sacc_like/marginalized_sacc_like.py` | CosmoSiS `sacc_like.py`, modified | SACC likelihood with analytic marginalisation over A and N, with flat priors. |
| `Marginalized_sacc_like/marginalized_sacc_like_priors.py` | CosmoSiS `sacc_like.py`, modified | The same, with Gaussian priors on the nuisance amplitudes read from a file. Used in the paper. |
| `hmcode2020_emu_interface_changed.py` | HMcode2020Emu, modified | Background redshift grid extended to z = 1100 for CMB lensing; also writes `H(z)`, `zstar` and `chistar` for the Weyl modules. |
| `example_ini_files/` | new | Example pipeline, values file, cosmology priors and nuisance priors. |
| `results/` | new | Posterior summary and parameter covariance of the baseline linear analysis of the paper. |

Each file begins with a docstring giving its origin, what changed and where it goes in the pipeline.

## Requirements

- [CosmoSiS](https://cosmosis.readthedocs.io) and the [CosmoSiS standard library](https://github.com/joezuntz/cosmosis-standard-library) (tested with version 3.25.2)
- [HMcode2020Emu](https://github.com/MariaTsedrik/HMcode2020Emu)
- [sacc](https://github.com/LSSTDESC/sacc)
- optionally [nautilus](https://nautilus-sampler.readthedocs.io) for sampling

## Installation

The paths in the example ini files are relative to the root of the CosmoSiS standard library, which is where CosmoSiS is usually run from.

1. Clone this repository into the root folder of the CosmoSiS standard library:
   ```bash
   cd cosmosis-standard-library
   git clone https://github.com/<owner>/cosmosis_weyl_cmblensing.git
   ```
2. **Projection helpers.** `project_2d.py` imports `projection_tools` from its own folder. Copy the helper package next to it:
   ```bash
   cp -r structure/projection/projection_tools cosmosis_weyl_cmblensing/Custom_CosmoSIS_modules/
   ```
3. **Likelihood.** The marginalised likelihoods import `sacc_likelihoods.py` from the standard library's SACC folder. Copy them there:
   ```bash
   cp cosmosis_weyl_cmblensing/Marginalized_sacc_like/*.py likelihood/sacc/
   ```

## Pipeline

The pipeline is in `example_ini_files/example_Jhat_marginalized_NA.ini`. The order of the modules matters, because the `effective_pk_*` modules overwrite the power spectra in the data block.

```
consistency
hmc_emu               # hmcode2020_emu_interface_changed.py, zmax_background = 1100
sacc_nz
pk_to_cl_mag          # magnification terms, from the standard spectra
effective_pk_GGL      # must come first: stores P_lin(k, z*) and the boost B
pk_to_cl_GGL          # -> galaxy_cmbkappa_cl
effective_pk_GC
pk_to_cl_gg           # -> galaxy_cl (non-Limber below ell = 200)
effective_pk_GGL_2    # k^2 templates; skip all four for the linear analysis
pk_to_cl_GGL_2        # -> galaxy_cmbkappa_cl_2
effective_pk_GC_2
pk_to_cl_gg_2         # -> galaxy_cl_2
J_bin_bias
b_bin_bias
;A_bin_bias           # only with explicit sampling (see below)
;N_bin_bias           # only with explicit sampling (see below)
add_magnification
sacc_like             # marginalized_sacc_like_priors.py
```

All projections use the modified `project_2d.py` from this repository.

### Treatment of the nuisance terms

For each lens bin i, the model adds a scale-dependent term A (a k²P(k) template) and a constant term N, separately for C_gg and C_gκ (`Agg_i`, `AgCMB_i`, `Ngg_i`, `NgCMB_i`). They can be handled in two ways:

1. **Analytic marginalisation (recommended, used in the paper).** Use `marginalized_sacc_like_priors.py` as the likelihood, and leave `A_bin_bias` and `N_bin_bias` out of the pipeline. Gaussian priors are set in `nuisance_prior_file` (see `nuisance_gaussian_priors_nonlinear.ini`); every N amplitude needs one. With `marginalize_A = F`, only N is marginalised, and the four `*_2` modules can be left out. The best-fit amplitudes are saved as `data_vector/nuisance_best_<name>`.
2. **Explicit sampling.** Use the standard CosmoSiS `sacc_like.py`, include `A_bin_bias` and `N_bin_bias` after `b_bin_bias` and `J_bin_bias`, and add the amplitudes to the values file (sections `Agg_bin_bias`, `AgCMB_bin_bias`, `Ngg_bin_bias`, `NgCMB_bin_bias`). Do not combine the A/N modules with the marginalised likelihood, or the terms are counted twice.

`marginalized_sacc_like.py` has flat priors on all amplitudes. It is included for completeness.

### Sampled parameters

| Section | Parameters | Meaning |
|---|---|---|
| `b_bin_bias` | `bhat1 … bhatn` | b̂ᵢ = bᵢ σ₈(zᵢ) (assuming GR) |
| `J_bin_bias` | `Jhat1 … Jhatn` | Ĵᵢ = Ω_m(zᵢ) σ₈(zᵢ) (assuming GR) |

The galaxy bias in `bias_lens` is fixed to 1, since it is absorbed into b̂. The cosmological parameters set the background and the shape of P(k) at z*. `Jhat_values.ini` gives the ΛCDM fiducial values for the 8 bins of the paper.

## Data

This repository contains no data file at the moment. The likelihood expects a SACC file with:

- data types `cl_gg` (auto-spectra only) and `cl_gk`;
- lens tracers named `lens_0 … lens_{n-1}`. The nuisance parameters are numbered from 1, so `lens_0` corresponds to `Agg1`.
- a CMB-lensing tracer; in the example it is called `KappaPR4_0`, and the scale cuts in the ini file use that name.
- bandpower windows, which are used for the theory and for the nuisance templates.

The number of bins is read from the file. The scale cuts in the example ini file correspond to k_max = 0.3 Mpc⁻¹ (Table I of the paper).

## Results

`results/` contains the posteriors of the baseline linear analysis of Grimm, Harscouet & Alonso (2026), which uses the Planck PR4 GMV CMB-lensing map. "Linear" means using linear scale only, (k_max = 0.15/Mpc) and no A terms: the `*_2` modules are left out and `marginalize_A = F`.

- `parameters_results.txt`: posterior mean, standard deviation and 16th, 50th and 84th percentiles of the sampled parameters (Ω_m, h, Ω_b, n_s, A_s, Ĵ₁…Ĵ₈, b̂₁…b̂₈) and of the derived σ₈.
- `covariance_matrix.txt`: the 22 × 22 posterior covariance of the same parameters.

Parameters are named `section--name`, as in CosmoSiS output. Both files are tab-separated, with a one-line `#` header, and can be read with pandas:

```python
import pandas as pd
params = pd.read_csv("results/parameters_results.txt", sep="\t", comment="#", index_col=0)
cov = pd.read_csv("results/covariance_matrix.txt", sep="\t", comment="#", index_col=0)
```

## Citation

If you use this code, please cite:

- Grimm, Harscouet & Alonso (2026), arXiv:2612.XXXXX (TBA)
- Tutusaus et al. (2024), [arXiv:2312.06434](https://arxiv.org/abs/2312.06434)
- CosmoSiS: Zuntz et al. (2015), [arXiv:1409.3409](https://arxiv.org/abs/1409.3409), and the references for the modules you use, listed in the [CosmoSiS documentation](https://cosmosis.readthedocs.io)
- HMcode2020Emu: see the reference in its [repository](https://github.com/MariaTsedrik/HMcode2020Emu)

## License

This repository is released under the [BSD 2-Clause licence](LICENSE). Files derived from other codes keep their original licences, which are in `licenses/`: CosmoSiS (BSD 2-Clause) and HMcode2020Emu (MIT).
