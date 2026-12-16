"""
Per-bin b_hat amplitudes for galaxy clustering x CMB lensing
(Weyl-potential measurement, Tutusaus et al. 2024, arXiv:2312.06434).

Adapted from cosmosis_weyl/cosmosis_modules/b_bin_bias.py
(https://github.com/itutusaus/cosmosis_weyl), which itself follows the
CosmoSiS standard-library binwise_bias module. The original applies b_hat
to galaxy clustering and galaxy-galaxy lensing; this version applies it to
galaxy clustering and galaxy x CMB lensing.

With the effective spectra of effective_pk_GC.py / effective_pk_GGL.py,
for lens bins i, j:
    galaxy_cl, bin_i_j          *= b_hat_i * b_hat_j
    galaxy_cmbkappa_cl, bin_i_1 *= b_hat_i
(the J_hat_i factor of the cross-spectrum is applied by
J_bin_bias_CMBlens.py). b_hat_i = b_i sigma_8(z_i) is read from
b_bin_bias/bhat<i> (i = 1..n; bhat0 for all bins if perbin = F).

Changes from the original:
  * galaxy_shear_cl / galaxy_shear_xi replaced by galaxy_cmbkappa_cl /
    galaxy_cmbkappa_xi (one "source" bin: the CMB);
  * the galaxy_intrinsic_cl term (intrinsic alignments, rescaled by
    1/sigma_8(z_eff) at hard-coded DES Y3 redshifts) is removed, as it
    does not apply to CMB lensing;
  * unused imports removed.

Options (unchanged): perbin (default T), auto_only (default F),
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
        print("Applying b bin biases to C_ell values")
    else:
        print("Applying b bin biases to xi values")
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
        # per-bin - use b1,b2,b3, ...
        biases = [block["b_bin_bias", "bhat%d" % pos_bin]
                  for pos_bin in range(1, n_z_bins_pos + 1)]

    else:
        # all the same - just use b0
        biases = [block["b_bin_bias", "bhat0"] for pos_bin in range(n_z_bins_pos)]

        
    for pos_bin1 in range(n_z_bins_pos):
        bias1 = biases[pos_bin1]

        if apply_to_cl:
            if block.has_section('galaxy_cmbkappa_cl'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block["galaxy_cmbkappa_cl", name] *= bias1
                
            if block.has_section('galaxy_cl'):
                for pos_bin2 in range(pos_bin1 + 1):
                    if auto_only:
                        if pos_bin2 != pos_bin1:
                            continue
                    bias2 = biases[pos_bin2]
                    name = "bin_{}_{}".format(pos_bin1 + 1, pos_bin2 + 1)
                    block['galaxy_cl', name] *= bias1 * bias2


        else:
            if block.has_section('galaxy_xi'):
                for pos_bin2 in range(pos_bin1 + 1):
                    if auto_only:
                        if pos_bin2 != pos_bin1:
                            continue
                    bias2 = biases[pos_bin2]
                    name = "bin_{}_{}".format(pos_bin1 + 1, pos_bin2 + 1)
                    block['galaxy_xi', name] *= bias1 * bias2

            if block.has_section('galaxy_cmbkappa_xi'):
                for shear_bin in range(n_z_bins_shear):
                    name = "bin_{}_{}".format(pos_bin1 + 1, shear_bin + 1)
                    block['galaxy_cmbkappa_xi', name] *= bias1


    return 0
