"""
Per-bin J_hat amplitudes for galaxy clustering x CMB lensing
(Weyl-potential measurement, Tutusaus et al. 2024, arXiv:2312.06434).

Adapted from cosmosis_weyl/cosmosis_modules/J_bin_bias.py
(https://github.com/itutusaus/cosmosis_weyl). The original applies J_hat to
galaxy-galaxy lensing; this version applies it to galaxy x CMB lensing.

With the effective spectrum of effective_pk_GGL.py, for lens bin i:
    galaxy_cmbkappa_cl, bin_i_1 *= J_hat_i
(the b_hat_i factor is applied by b_bin_bias_CMBlens.py), where
J_hat_i = Omega_m(z_i) sigma_8(z_i) Sigma(z_i) is read from
J_bin_bias/Jhat<i> (i = 1..n; Jhat0 for all bins if perbin = F).

Changes from the original:
  * galaxy_shear_cl / galaxy_shear_xi replaced by galaxy_cmbkappa_cl /
    galaxy_cmbkappa_xi (one "source" bin: the CMB).

Options (unchanged): perbin (default T), auto_only (unused here),
apply_to_cl (default T). Only the C_ell branch (apply_to_cl = T) has been
used in this work; the xi branch is untested.
"""

from builtins import range
from cosmosis.datablock import option_section


def setup(options):
    perbin = options.get_bool(option_section, "perbin", True)
    auto_only = options.get_bool(option_section, "auto_only", False)
    apply_to_cl = options.get_bool(option_section, "apply_to_cl", True)
    if apply_to_cl:
        print("Applying J bin biases to C_ell values")
    else:
        print("Applying J bin biases to xi values")
    return perbin, auto_only, apply_to_cl

def bins_count_cl(block):
    n_z_bins_shear = 0
    n_z_bins_pos = 0
    
    if block.has_section('galaxy_cmbkappa_cl'):
        if "galaxy_cmbkappa_xi" in block:
            raise ValueError("""You've asked to apply binwise bias to the C(l)s, but we found xis
                in the block, so this almost definitely unintended""")
        n_z_bins_shear = block["galaxy_cmbkappa_cl", "nbin_b"]
        n_z_bins_pos = block["galaxy_cmbkappa_cl", "nbin_a"]

    if n_z_bins_pos==0:
        raise ValueError("Used bin bias module with apply_to_cl=T but did not find any C_ell density tracers")

    return n_z_bins_pos, n_z_bins_shear

def bins_count_xi(block):
    n_z_bins_shear = 0
    n_z_bins_pos = 0
    
    if block.has_section('galaxy_cmbkappa_xi'):
        n_z_bins_shear = block["galaxy_cmbkappa_xi", "nbin_b"] # Should be just one bin (there is only one CMB)
        n_z_bins_pos = block["galaxy_cmbkappa_xi", "nbin_a"]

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
        biases = [block["J_bin_bias", "Jhat%d" % pos_bin]
                  for pos_bin in range(1, n_z_bins_pos + 1)]
    else:
        # all the same - just use b0
        biases = [block["Jbin_bias", "Jhat0"] for pos_bin in range(n_z_bins_pos)]


    for pos_bin1 in range(n_z_bins_pos):
        bias1 = biases[pos_bin1]

        if apply_to_cl:
            if block.has_section('galaxy_cmbkappa_cl'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block["galaxy_cmbkappa_cl", name] *= bias1


        else:
            if block.has_section('galaxy_cmbkappa_xi'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block['galaxy_cmbkappa_xi', name] *= bias1

    return 0
