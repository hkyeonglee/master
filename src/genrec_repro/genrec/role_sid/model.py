"""Read-only reuse of official LETTER RQVAE; only role quantization is added."""
import importlib.util
import sys
from pathlib import Path
import torch
from genrec.common import LETTER_DIR


def official_class():
    package='_genrec_official_letter_models'
    if package not in sys.modules:
        path=Path(LETTER_DIR)/'RQ-VAE/models'
        import types
        mod=types.ModuleType(package);mod.__path__=[str(path)];sys.modules[package]=mod
    from importlib import import_module
    return import_module(package+'.rqvae').RQVAE


def make_branch(text_dim,cf,args):
    Base=official_class()
    class RoleBranch(Base):
        def relation_quantize(self,x):
            # Hard nearest-code forward values, identical to deployment quantization (no batch Sinkhorn).
            # Encoder STE + direct selected-codebook gradient, only on the new relation loss path.
            z=self.encoder(x); residual=z; hard=torch.zeros_like(z)
            for layer in self.rq.vq_layers:
                code=layer.embedding.weight
                d=residual.square().sum(-1,keepdim=True)+code.square().sum(-1)[None,:]-2*residual@code.T
                index=d.argmin(-1);part=layer.embedding(index)
                hard=hard+part;residual=residual-part
            return hard+z-z.detach()

        def hard_indices(self,x):
            with torch.no_grad():
                z=self.encoder(x);parts=[]
                for layer in self.rq.vq_layers:
                    code=layer.embedding.weight
                    d=z.square().sum(-1,keepdim=True)+code.square().sum(-1)[None,:]-2*z@code.T
                    ix=d.argmin(-1);parts.append(ix);z=z-layer.embedding(ix)
                return torch.stack(parts,dim=-1)
    kw=dict(in_dim=text_dim,cf_embedding=cf,**args)
    return RoleBranch(**kw)


def diversity_labels(branch,seed=None):
    # Same settings as official Trainer.constrained_km; constrained clusters keep >1 codes per cluster.
    from k_means_constrained import KMeansConstrained
    labels={}
    for j,layer in enumerate(branch.rq.vq_layers):
        x=layer.embedding.weight.detach().cpu().numpy()
        if len(x)<20:raise ValueError('official diversity requires >=20 codes per level')
        km=KMeansConstrained(n_clusters=10,size_min=min(len(x)//20,10),size_max=60,
                            max_iter=10,n_init=10,n_jobs=1,random_state=seed)
        labels[str(j)]=km.fit_predict(x).tolist()
    return labels
