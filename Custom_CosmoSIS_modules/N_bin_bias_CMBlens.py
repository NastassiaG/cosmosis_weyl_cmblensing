"""
Per-bin constant nuisance terms N for galaxy clustering x CMB lensing.

This module's structure follows
b_bin_bias_CMBlens.py, but it adds a term to the spectra instead of
rescaling them.

For each lens bin i, adds a scale-independent (shot-noise-like) offset:

    galaxy_cl, bin_i_i          += Ngg_i
    galaxy_cmbkappa_cl, bin_i_1 += NgCMB_i

The amplitudes are in units of C_ell and are read from
    Ngg_bin_bias/Ngg<i>  and  NgCMB_bin_bias/NgCMB<i>   (i = 1..n).

This is the explicit-sampling counterpart of the N templates in
marginalized_sacc_like*.py: since the bandpower binning is linear, adding
N to C_ell before binning is the same as adding N times the window
response to C_ell = 1, so the amplitudes have the same meaning there
(compare with the nuisance_best_<name> outputs).

Use and position in the pipeline
--------------------------------
Only include this module when the nuisance amplitudes are sampled
explicitly, i.e. together with the original CosmoSiS sacc likelihood
(likelihood/sacc/sacc_like.py). Do NOT include it with
marginalized_sacc_like.py or marginalized_sacc_like_priors.py: these
already add the same terms analytically, so they would be counted twice.

The module must come after all C_ell have been computed and rescaled,
directly before the likelihood:

    effective_pk_GGL -> project_2d -> effective_pk_GC -> project_2d
        (galaxy_cl, galaxy_cmbkappa_cl)
    effective_pk_GGL_2 -> project_2d -> effective_pk_GC_2 -> project_2d
        (galaxy_cl_2, galaxy_cmbkappa_cl_2)
    b_bin_bias_CMBlens -> J_bin_bias_CMBlens
    A_bin_bias_CMBlens -> N_bin_bias_CMBlens   (either order)
    sacc_like

In particular it must run after b_bin_bias_CMBlens and J_bin_bias_CMBlens,
so that the nuisance terms are added to the final spectra and are not
rescaled by b_hat or J_hat.

Options
-------
perbin       must be T (one amplitude per lens bin); F raises an error.
auto_only    if T, only the auto-bin clustering spectra bin_i_i are
             modified. If F, the cross-bin spectra bin_i_j (j < i) also
             receive the term, with the amplitude of bin i. Set T for
             consistency with the marginalised likelihood, which only
             supports auto-bin clustering spectra.
apply_to_cl  must be T: only C_ell are supported. With F the module
             does nothing.

An amplitude must be defined in the values file for every lens bin
1..n, where n is the number of lens bins in the C_ell sections (also
for bins removed by scale cuts; fix those to 0).
"""

from builtins import range
from cosmosis.datablock import option_section


def setup(options):
    perbin = options.get_bool(option_section, "perbin", True)
    auto_only = options.get_bool(option_section, "auto_only", False)
    apply_to_cl = options.get_bool(option_section, "apply_to_cl", True)
    if apply_to_cl:
        print("Applying N bin biases to C_ell values")
    else:
        print("Applying N bin biases to xi values")
    return perbin, auto_only, apply_to_cl

def bins_count_cl(block):
    n_z_bins_shear = 0
    n_z_bins_pos = 0
    
    if block.has_section('galaxy_cmbkappa_cl'):
        if "galaxy_cmbkappa_xi" in block:
            raise ValueError("""You've asked to apply binwise bias to the C(l)s, but we found xis
                in the block, so this almost definitely unintended""")
        n_z_bins_shear = block["galaxy_cmbkappa_cl", "nbin_b"] #This should only be one bin (there is just one CMB)
        n_z_bins_pos = block["galaxy_cmbkappa_cl", "nbin_a"]

    if block.has_section('galaxy_cl'):
        if "galaxy_xi" in block:
            raise ValueError("""You've asked to apply binwise bias to the C(l)s, but we found xis
                in the block, so this almost definitely unintended""")
        n_z_bins_pos = block["galaxy_cl", "nbin"]

    if n_z_bins_pos==0:
        raise ValueError("Used bin bias module with apply_to_cl=T but did not find any C_ell density tracers")

    return n_z_bins_pos, n_z_bins_shear

# Note that xi's have not been used in Grimm, Harscouet & Alonso (2026), so the next section might not be sufficiently tested
def bins_count_xi(block):
    n_z_bins_shear = 0
    n_z_bins_pos = 0
    
    if block.has_section('galaxy_cmbkappa_xi'):
        n_z_bins_shear = block["galaxy_cmbkappa_xi", "nbin_b"]
        n_z_bins_pos = block["galaxy_cmbkappa_xi", "nbin_a"]

    if block.has_section('galaxy_xi'):
        n_z_bins_pos = block["galaxy_xi", "nbin_a"]

    if n_z_bins_pos==0:
        raise ValueError("Used bin bias module with apply_to_cl=F but did not find any xi density tracers")

    return n_z_bins_pos, n_z_bins_shear


def execute(block, options):
    perbin, auto_only, apply_to_cl = options

    if apply_to_cl:
        n_z_bins_pos, n_z_bins_shear = bins_count_cl(block)
    else:
        n_z_bins_pos, n_z_bins_shear = bins_count_xi(block)


    # We may be doing per-bin biases or a single global value
    if perbin:
        # per-bin - use N1,N2,N3, ...
        biases_NgCMB = [block["NgCMB_bin_bias", "NgCMB%d" % pos_bin]
                    for pos_bin in range(1, n_z_bins_pos + 1)]
        biases_Ngg = [block["Ngg_bin_bias", "Ngg%d" % pos_bin]
                    for pos_bin in range(1, n_z_bins_pos + 1)]
    else:
        raise ValueError("perbin must be True for this module, since we are using per-bin biases")

        
    for pos_bin1 in range(n_z_bins_pos):
        bias_NgCMB1 = biases_NgCMB[pos_bin1]
        bias_Ngg1 = biases_Ngg[pos_bin1]

        if apply_to_cl:
            # Replace galaxy_shear_cl by galaxy_cmbkappa_cl
            if block.has_section('galaxy_cmbkappa_cl'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block["galaxy_cmbkappa_cl", name] += bias_NgCMB1
                
            if block.has_section('galaxy_cl'):
                for pos_bin2 in range(pos_bin1 + 1):
                    if auto_only:
                        if pos_bin2 != pos_bin1:
                            continue
                    name = "bin_{}_{}".format(pos_bin1 + 1, pos_bin2 + 1)
                    block['galaxy_cl', name] += bias_Ngg1


    return 0
