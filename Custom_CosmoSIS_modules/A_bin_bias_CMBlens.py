"""
Per-bin scale-dependent nuisance terms A for galaxy clustering x CMB lensing.

This modules structure follows
b_bin_bias_CMBlens.py, but it adds a term to the spectra instead of
rescaling them.

For each lens bin i, adds a template proportional to k^2 P_eff(k),
computed by effective_pk_GC_2.py / effective_pk_GGL_2.py and projected
into the sections galaxy_cl_2 and galaxy_cmbkappa_cl_2:

    galaxy_cl, bin_i_i          += Agg_i   * galaxy_cl_2, bin_i_i
    galaxy_cmbkappa_cl, bin_i_1 += AgCMB_i * galaxy_cmbkappa_cl_2, bin_i_1

This absorbs scale-dependent effects not captured by the model (e.g.
higher-order galaxy bias) at leading order in k^2. The amplitudes are
dimensionless, with the normalisation set by k_pivot = 0.15 Mpc^-1 in the
*_2 modules. They are read from
    Agg_bin_bias/Agg<i>  and  AgCMB_bin_bias/AgCMB<i>   (i = 1..n).
Note that galaxy_cl_2 and galaxy_cmbkappa_cl_2 are overwritten by the
rescaled templates (A_i times the template).

This is the explicit-sampling counterpart of the A templates in
marginalized_sacc_like*.py; the amplitudes have the same meaning there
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
        print("Applying A bin biases to C_ell values")
    else:
        print("Applying A bin biases to xi values")
    return perbin, auto_only, apply_to_cl

def bins_count_cl(block):
    n_z_bins_shear = 0
    n_z_bins_pos = 0
    
    # Replace galaxy_shear_cl by galaxy_cmbkappa_cl
    if block.has_section('galaxy_cmbkappa_cl'):
        if "galaxy_cmbkappa_xi" in block:
            raise ValueError("""You've asked to apply binwise bias to the C(l)s, but we found xis
                in the block, so this almost definitely unintended""")
        n_z_bins_shear = block["galaxy_cmbkappa_cl", "nbin_b"] #This should only be one bin (there is just one CMB)
        n_z_bins_pos = block["galaxy_cmbkappa_cl", "nbin_a"]

    # Leave anything concerning galaxy_cl as it is
    if block.has_section('galaxy_cl'):
        if "galaxy_xi" in block:
            raise ValueError("""You've asked to apply binwise bias to the C(l)s, but we found xis
                in the block, so this almost definitely unintended""")
        n_z_bins_pos = block["galaxy_cl", "nbin"]

    if n_z_bins_pos==0:
        raise ValueError("Used bin bias module with apply_to_cl=T but did not find any C_ell density tracers")

    return n_z_bins_pos, n_z_bins_shear

# I don't think we will need anything that includes xi's, but I'll adapt it to galaxy_cmbkappa_xi anyways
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
        # per-bin - use b1,b2,b3, ...
        biases_AgCMB = [block["AgCMB_bin_bias", "AgCMB%d" % pos_bin]
                  for pos_bin in range(1, n_z_bins_pos + 1)]
        biases_Agg = [block["Agg_bin_bias", "Agg%d" % pos_bin]
                  for pos_bin in range(1, n_z_bins_pos + 1)]
    else:
        raise ValueError("perbin must be True for this module, since we are using per-bin biases")

    #I'm commenting the next few lines, I don't think we need any of it (sig8z was used for intrinsic alignments)
    #z=block[names.matter_power_nl,"z"]
    #sig8_z=block[names.growth_parameters,"sigma_8"]
    #sig8z_fun=interp1d(z,sig8_z)
    #sig8z=[sig8z_fun(0.3),sig8z_fun(0.475),sig8z_fun(0.625),sig8z_fun(0.775),sig8z_fun(0.9),sig8z_fun(1.0)]
        
    for pos_bin1 in range(n_z_bins_pos):
        bias_AgCMB1 = biases_AgCMB[pos_bin1]
        bias_Agg1 = biases_Agg[pos_bin1]

        if apply_to_cl:
            # Replace galaxy_shear_cl by galaxy_cmbkappa_cl
            if block.has_section('galaxy_cmbkappa_cl'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block["galaxy_cmbkappa_cl_2", name] *= bias_AgCMB1
                    block["galaxy_cmbkappa_cl", name] += block["galaxy_cmbkappa_cl_2", name] 
                
            if block.has_section('galaxy_cl'):
                for pos_bin2 in range(pos_bin1 + 1):
                    if auto_only:
                        if pos_bin2 != pos_bin1:
                            continue
                    name = "bin_{}_{}".format(pos_bin1 + 1, pos_bin2 + 1)
                    block['galaxy_cl_2', name] *= bias_Agg1
                    block['galaxy_cl', name] += block['galaxy_cl_2', name] 


    return 0
