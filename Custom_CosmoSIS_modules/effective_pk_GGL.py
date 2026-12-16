"""
Effective non-linear power spectrum for galaxy x lensing correlations
(Weyl-potential measurement, Tutusaus et al. 2024, arXiv:2312.06434).

Adapted from cosmosis_weyl/cosmosis_modules/effective_pk_GGL.py
(https://github.com/itutusaus/cosmosis_weyl). The name is kept for
consistency with the original, but the module applies to any galaxy x
lensing cross-correlation: here it is used for galaxy clustering x CMB
lensing. The tracer only enters later, through the lensing kernel in
project_2d.

Replaces matter_power_nl/P_K by
    B(k,z) * P_lin(k,z*) / sigma_8(z*)^2 * (H(z)/H0)^2 / [(1+z)^3 Omega_m0],
so the J_hat(z) amplitudes can be sampled as free parameters.

Changes from the original:
  * stores P_lin(k,z*) as matter_power_lin/Plin_star and the boost
    B = P_NL/P_lin as matter_power_nl/B; effective_pk_GC.py and the
    *_2 variants read them, so this module must run first;
  * removed unused imports and the printout of J_hat fiducials.
"""

from cosmosis.datablock import names 
import numpy as np
    
def setup(options):
    return []
    
def execute(block, config):
    # Getting Plin at z=zstar
    Plin_star=block[names.matter_power_lin,"P_K"][-1,:]
    block[names.matter_power_lin,"Plin_star"] = Plin_star

    # Speed of light in km/s
    c = 299792.458

    # Getting different quantities from the datablock
    H=block[names.growth_parameters, "H"]
    H0=block[names.cosmological_parameters, "h0"]*100.
    z=block[names.matter_power_nl,"z"]
    B=block[names.matter_power_nl,"P_K"]/block[names.matter_power_lin, "P_K"]


    Omega_m0=block[names.cosmological_parameters, "Omega_m"]
    #sig8_z=block[names.growth_parameters,"sigma_8"]
    
    # Getting sigma8 at z=zstar
    sig8_star=block[names.growth_parameters,"sigma_8"][-1]
    #print('sigma_8 values',block[names.growth_parameters,"sigma_8"])

    #Replacing the nonlinear matter power spectra by the effective one removing Jhat
    block[names.matter_power_nl,"P_K"] = B*Plin_star/sig8_star**2*np.array((H/H0)**2/(1.+z)**3/Omega_m0).reshape(len(z),1)

    #Storing the boost into the data block (used by effective_pk_GC.py)
    block[names.matter_power_nl,"B"] = B
    
    #Printing Jhat fiducials
    #Jhat_z=(np.array(sig8_z*Omega_m0*(1.+z)**3*H0**2/H**2).reshape(len(z)))
    #Jhat_func=interp1d(z,Jhat_z)
    #print('Jhat fiducials:',Jhat_func([0.16, 0.32, 0.47, 0.63, 0.79, 0.92, 1.59, 2.71]))
    
    return 0
