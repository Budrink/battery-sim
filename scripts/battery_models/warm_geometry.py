"""Model-specific warm cylinder priors; fixture h is never transferred."""
import json
from pathlib import Path
import numpy as np


def cylinder_prior(model):
    if model=='samsung-inr21700-30t':
        return dict(kind='cylinder',radius_m=.0105,length_m=.070,wall_m=.0002,
            shell_density_kg_m3=7850.,shell_cp_j_kg_k=500.,shell_conductivity_w_m_k=15.,
            evidence='Nominal21700 envelope; steel0.2mm/rho/cp/k priors, no FSRI gas fixture coefficients'),np.r_[np.log([2e6,1.,15.]),np.zeros(5)],None
    if model=='lg-inr18650hg2':
        path=Path('examples/battery-models/lg-inr18650hg2-v1.json');prior=json.loads(path.read_text())
        t=prior['thermal'];shell=t['shell'];contents=t['contents'];shape=prior['geometry']
        r=shape['outer_diameter_m']/2;length=shape['outer_height_m'];wall=shell['thickness_m']
        volume=np.pi*(r-wall)**2*(length-2*wall);kr=contents['conductivity_w_per_m_k'][0]
        entropy=np.interp(np.linspace(0,100,5),prior['electrical_heat']['soc_percent'],prior['electrical_heat']['entropy_mv_per_k'])
        return dict(kind='cylinder',radius_m=r,length_m=length,wall_m=wall,
            shell_density_kg_m3=shell['density_kg_m3'],shell_cp_j_kg_k=shell['specific_heat_j_kg_k'],
            shell_conductivity_w_m_k=shell['conductivity_w_per_m_k'][0],
            contents_contact_h_w_m2_k=shell['contents_contact_h'],axial_conductivity_ratio=contents['conductivity_w_per_m_k'][2]/kr,
            evidence='Retained HG2 intact cylinder/steel/contact/anisotropy seed. Chamber convection newly fitted; not KIT oil-bath h.'),np.r_[np.log([contents['heat_capacity_j_per_k']/volume,kr,15.]),entropy],path
    raise ValueError('No model-specific cylinder prior: do not substitute a cylinder for pouch')
