"""Build the full neural architecture for the molecular comparisons."""
from cliffordstf.models.wrapper import CliffordSTFWrapper


def make_model(args):
    return CliffordSTFWrapper(energy_readout_divisor=getattr(args,"energy_readout_divisor",1.),
            use_edge_stf2=getattr(args,"use_edge_stf2",False),
            direct_forces=not args.conservative, norm_eps=args.norm_eps,
            use_compile=args.fused,compile_mode="stf_blocks",n_channels=60,n_hidden_output=60,n_interactions=5,n_rbf=50,cutoff=6.,
            stf_mode="stf2+stf3",use_hodge_forces=True,use_cross_track=True,use_adaptive_routing=True,
            routing_mode="learned",use_self_interaction=False,use_gp_readout=False).cuda()
