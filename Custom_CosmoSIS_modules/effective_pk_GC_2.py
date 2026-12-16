"""
k^2-weighted effective power spectra for the galaxy-clustering nuisance
template (A_gg) of the marginalised likelihood.

Same as effective_pk_GC.py, but both effective spectra are
multiplied by (k/k_pivot)^2, with k in 1/Mpc (k_h * h) and
k_pivot = 0.15 Mpc^-1 (hard-coded). k_pivot only sets the normalisation,
and so the units, of the template amplitudes A; their priors (if any)
depend on it.

Replaces
  * matter_power_lin/P_K by (k/k_pivot)^2 times the effective linear
    spectrum of effective_pk_GC.py (first row P_lin(k,z*)/sigma_8(z*)^2,
    other rows unchanged), and
  * matter_power_nl/P_K by (k/k_pivot)^2 * B(k,z) * P_lin(k,z*) / sigma_8(z*)^2.

Requires matter_power_lin/Plin_star and matter_power_nl/B from 
effective_pk_GGL.py. Like the other effective_pk modules it overwrites P_K in
place, so in the pipeline it must come after the projection of the baseline
spectra, followed by a second projection step that writes the template sections 
(galaxy_cl_2, galaxy_cmbkappa_cl_2) read by marginalized_sacc_like*.py. In
particular, effective_pk_GC.py must not run after this module: it would reuse the
k^2-weighted rows of matter_power_lin/P_K.
"""

from cosmosis.datablock import names
import numpy as np
    
def setup(options):
    return []
    
def execute(block, config):
    # Getting Plin_star from data block (has been stored while running effective_pk_GGL)
    Plin_star = block[names.matter_power_lin, "Plin_star"]
   
    # Getting sigma8 at z=zstar
    sig8_star=block[names.growth_parameters,"sigma_8"][-1]

    # Adding this for the multiplication with k^2; k_h has units h/Mpc; multiply by h to get units of 1/Mpc
    k=block[names.matter_power_nl,"k_h"]*block[names.cosmological_parameters, "h0"]
    k_pivot = 0.15 # sets pivot scale in units of 1/Mpc
    
    # Computing the effective power spectra that goes into the linear part
    Peff=np.vstack((Plin_star/sig8_star**2,block[names.matter_power_lin,"P_K"][1:,:]))

    # Replacing Plin by the effective spectra multiplied by k^2
    block[names.matter_power_lin,"P_K"] = (k/k_pivot)**2*Peff

    # Getting the boost from the datablock
    B=block[names.matter_power_nl,"B"]
    

    #Replacing the nonlinear matter power spectra by the effective one and multiplying by k^2
    Peff2 = B*(k/k_pivot)**2*Plin_star/sig8_star**2
    block[names.matter_power_nl,"P_K"] = Peff2
    
    return 0
