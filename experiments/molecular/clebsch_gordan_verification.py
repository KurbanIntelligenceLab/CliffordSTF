"""Compare the implemented Cartesian intertwiners with independent spherical CG products."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from sympy.physics.wigner import clebsch_gordan
from cliffordstf.models import stf

@lru_cache(None)
def cg(a,b,c):
    return np.array([[[float(clebsch_gordan(a,b,c,i,j,k)) for j in range(-b,b+1)]
                      for i in range(-a,a+1)] for k in range(-c,c+1)])

def main():
    e = np.eye(3)
    basis = {0:np.ones((1,1)),1:np.stack([(e[0]-1j*e[1])/np.sqrt(2),e[2],-(e[0]+1j*e[1])/np.sqrt(2)])}
    for l in (2,3):
        basis[l]=np.einsum('mij,ip,jq->mpq',cg(l-1,1,l),basis[l-1],basis[1]).reshape(2*l+1,-1)
    indices={0:[0],1:[0,1,2],2:[0,1,2,4,5],3:[0,1,2,4,5,13,14]}
    rng=np.random.default_rng(424)
    def inputs(l):
        coeff=rng.normal(size=(1025,3**l))@basis[l].conj().T
        cart=(coeff@basis[l]).real[:,indices[l]].copy()
        return coeff,torch.from_numpy(cart)
    def gp(x,y):
        alg=stf.CliffordAlgebra().double()
        return alg.geometric_product(stf.make_vec_mv(x),stf.make_vec_mv(y))
    channels={(1,1,0):lambda x,y:gp(x,y)[:,:1],(1,1,1):lambda x,y:stf.hodge_star_g2_to_vec(gp(x,y)),
              (1,1,2):stf.compute_stf2_product,(2,1,1):stf.contract_stf2_vec,
              (2,1,2):stf.contract_stf2_vec_to_stf2,(2,1,3):stf.compute_stf3_product,
              (2,2,0):stf.stf2_inner,(3,1,2):stf.contract_stf3_vec_to_stf2}
    rows=[]
    for (a,b,c),func in channels.items():
        coeff1,x=inputs(a)
        coeff2,y=inputs(b)
        ref=(np.einsum('kij,ni,nj->nk',cg(a,b,c),coeff1,coeff2)@basis[c])[:,indices[c]]
        obs=func(x,y).numpy()
        factor=np.vdot(ref[0],obs[0])/np.vdot(ref[0],ref[0])
        residual=np.abs(obs[1:]-factor*ref[1:]).max()
        assert np.linalg.norm(obs)>0 and residual<1e-10,(a,b,c,residual)
        rows.append(dict(channel=[a,b,c],scale=[factor.real,factor.imag],max_abs=residual))
    Path('clebsch_gordan_verification.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':
    main()
