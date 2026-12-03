"""Invariant angular energy features and their coefficient ordering."""
import numpy as np
import torch


def indices(nspecies,arm,rank3=False):
    # Columns per center type, first neighbor type and radial bin.
    k=1+(6 if rank3 else 4)*nspecies
    rows=np.arange(nspecies**2*8*k).reshape(-1,k)
    common=rows[:,:1+nspecies].ravel()
    weighted=rows[:,1+nspecies:1+2*nspecies].ravel()
    if rank3:
        quadrupole=rows[:,1+2*nspecies:1+3*nspecies].ravel()
        base=np.r_[common,weighted,quadrupole]
        if arm=="independent":
            return base
        block={"radial_quadrupole":4,"octupole":5}[arm]
        return np.r_[base,rows[:,1+block*nspecies:1+(block+1)*nspecies].ravel()]
    high=2 if arm=="independent" else 3
    extra=rows[:,1+high*nspecies:1+(high+1)*nspecies].ravel()
    return np.r_[common,weighted,extra]


def make_basis(z,explicit,rank3=False):
    elements=torch.unique(z,sorted=True)
    types=(z[:,None]==elements).double()
    s=len(elements)
    pairs=torch.einsum("ia,jb->abij",types,types).reshape(s*s,-1)
    eye=torch.eye(len(z),dtype=torch.float64)
    centers=torch.linspace(.5,5.5,8,dtype=torch.float32).double()
    def evaluate(pos):
        vector=pos[None,:,:]-pos[:,None,:]
        r=(vector.square().sum(-1)+eye).sqrt()
        u=vector/r[...,None]
        c=(.5+.5*torch.cos(torch.pi*r/6))*((r<6)*(1-eye))
        radial=torch.exp(-.5*((r[...,None]-centers)/.65).square())*c[...,None]
        if explicit:
            cosine=torch.einsum("ijd,ikd->ijk",u,u)
            mask=c[:,None,:,None]*types[None,None,:,:]*(1-eye)[None,:,:,None]
            p1=(cosine[...,None]*mask).sum(2)
            wp1=(cosine[...,None]*mask*(r/6)[:,None,:,None]).sum(2)
            p2=((1.5*cosine.square()-.5)[...,None]*mask).sum(2)
            count=mask.sum(2)
            if rank3:
                weighted_p2=((1.5*cosine.square()-.5)[...,None]*mask*(r/6)[:,None,:,None]).sum(2)
                p3=((2.5*cosine.pow(3)-1.5*cosine)[...,None]*mask).sum(2)
        else:
            diagonal=c[...,None]*types[None,:,:]
            totals=c@types
            count=totals[:,None,:]-diagonal
            vectors=torch.einsum("ij,ijd,jc->icd",c,u,types)
            weighted=torch.einsum("ij,ijd,jc->icd",c*r/6,u,types)
            tensor=torch.einsum("ij,ijd,ije,jc->icde",c,u,u,types)
            p1=torch.einsum("ijd,icd->ijc",u,vectors)-diagonal
            wp1=torch.einsum("ijd,icd->ijc",u,weighted)-diagonal*(r/6)[...,None]
            p2=1.5*torch.einsum("ijd,icde,ije->ijc",u,tensor,u)-.5*totals[:,None,:]-diagonal
            if rank3:
                wc=c*r/6
                wt=torch.einsum("ij,ijd,ije,jc->icde",wc,u,u,types)
                weighted_p2=1.5*torch.einsum("ijd,icde,ije->ijc",u,wt,u)-.5*(wc@types)[:,None,:]-diagonal*(r/6)[...,None]
                third=torch.einsum("ij,ijd,ije,ijf,jc->icdef",c,u,u,u,types)
                p3=2.5*torch.einsum("ijd,ije,ijf,icdef->ijc",u,u,u,third)-1.5*(p1+diagonal)-diagonal
        extra=(weighted_p2,p3) if rank3 else ()
        angular=torch.cat((torch.ones_like(r)[...,None],p1,wp1,p2,count,*extra),-1)
        products=(radial[...,None]*angular[:,:,None,:]).reshape(len(z)**2,-1)
        return (pairs@products).flatten()
    return evaluate


def _anchor_angular_terms(z):
    species = (z[:, None] == torch.tensor([1, 6, 8])).double()
    if not torch.all(species.sum(1) == 1):
        raise ValueError("This matched comparator supports H, C and O")
    pair_species = torch.einsum("ia,jb->abij", species, species).reshape(9, -1)
    eye = torch.eye(len(z), dtype=torch.float64)
    # These centers match the float32 linspace used inside the archived radial basis.
    centers = torch.linspace(.5, 5.5, 8).double()

    def descriptor(pos):
        d = pos[None, :, :] - pos[:, None, :]
        r = (d.square().sum(-1) + eye).sqrt()
        u = d / r[..., None]
        cutoff = (.5 + .5 * torch.cos(torch.pi*r/6)) * ((r < 6) * (1-eye))
        radial = torch.exp(-.5*((r[...,None]-centers)/.65)**2) * cutoff[...,None]
        count = cutoff @ species
        dipole = torch.einsum("ij,ijd,jc->icd", cutoff, u, species)
        moment2 = torch.einsum("ij,ijd,ije,jc->icde", cutoff, u, u, species)
        diagonal = cutoff[...,None] * species[None,:,:]
        p1 = torch.einsum("ijd,icd->ijc",u,dipole) - diagonal
        p2 = 1.5*torch.einsum("ijd,icde,ije->ijc",u,moment2,u) - .5*count[:,None,:] - diagonal
        angles = torch.cat((torch.ones_like(r)[...,None],torch.stack((p1,p2),-1).flatten(-2)),dim=-1)
        angular = (radial[...,None]*angles[...,None,:]).flatten(2)
        main = pair_species @ angular.reshape(-1,56)
        return main.flatten()

    return descriptor


def anchor_basis(z):
    original=_anchor_angular_terms(z)
    types=(z[:,None]==torch.tensor([1,6,8])).double()
    pairs=torch.einsum("ia,jb->abij",types,types).reshape(9,-1)
    eye=torch.eye(len(z),dtype=torch.float64)
    centers=torch.linspace(.5,5.5,8).double()

    def descriptor(pos):
        d=pos[None,:,:]-pos[:,None,:]
        r=(d.square().sum(-1)+eye).sqrt()
        u=d/r[...,None]
        cutoff=(.5+.5*torch.cos(torch.pi*r/6))*((r<6)*(1-eye))
        radial=torch.exp(-.5*((r[...,None]-centers)/.65)**2)*cutoff[...,None]
        p0=(cutoff@types)[:,None,:]-cutoff[...,None]*types[None,:,:]
        wc=cutoff*r/6
        moment1=torch.einsum("ij,ijd,jc->icd",wc,u,types)
        p1_extra=torch.einsum("ijd,icd->ijc",u,moment1)-wc[...,None]*types[None,:,:]
        add=torch.stack((p0,p1_extra),-1)
        feats=pairs@(radial[...,None,None]*add[:,:,None,:,:]).reshape(len(z)**2,48)
        return torch.cat((original(pos),feats.flatten()))
    return descriptor
