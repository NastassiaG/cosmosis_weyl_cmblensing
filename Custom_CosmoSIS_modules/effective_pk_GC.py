"""
Effective power spectra for galaxy clustering
(Weyl-potential measurement, Tutusaus et al. 2024, arXiv:2312.06434).

Adapted from cosmosis_weyl/cosmosis_modules/effective_pk_GC.py
(https://github.com/itutusaus/cosmosis_weyl).

Replaces
  * the first redshift row of matter_power_lin/P_K by
        P_lin(k,z*) / sigma_8(z*)^2   (other rows unchanged), and
  * matter_power_nl/P_K by
        B(k,z) * P_lin(k,z*) / sigma_8(z*)^2,
so the b_hat(z) = b(z) sigma_8(z) amplitudes can be sampled as free
parameters.

Changes from the original (the effective spectra are unchanged):
  * P_lin(k,z*) is read from matter_power_lin/Plin_star, stored by
    effective_pk_GGL.py, instead of being taken from the last row of
    matter_power_lin/P_K. effective_pk_GGL.py must therefore run before
    this module (this was already needed for the boost B). Note that the
    original effective_pk_GGL.py does not store Plin_star, so this file
    does not work with it;
  * removed unused imports and the printout of b_hat fiducials.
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
    
    # Computing the effective power spectra that goes into the linear part
    Peff=np.vstack((Plin_star/sig8_star**2,block[names.matter_power_lin,"P_K"][1:,:]))

    # Replacing Plin(k,z=0) by the effective spectra
    block[names.matter_power_lin,"P_K"] = Peff

    # Getting the boost from the datablock (has been stored while running effective_pk_GGL)
    B=block[names.matter_power_nl,"B"]
    
    #Replacing the nonlinear matter power spectra by the non-linear effective one 

    Peff2 = B*Plin_star/sig8_star**2
    block[names.matter_power_nl,"P_K"] = Peff2

    #Printing l_max 
    #k_max = 0.15 # in 1/Mpc
    #z=block[names.distances,"z"]
    #z_effs = np.array([0.16, 0.32, 0.47, 0.63, 0.79, 0.92, 1.59, 2.71])
    #D_C = block[names.distances, "D_C"]
    #D_C_func = interp1d(z,D_C)
    #l_max = k_max*D_C_func(z_effs)
    #print('l_max for k_max = ' + str(k_max) + ' at z_eff =',z_effs,':',l_max)

    return 0
