"""Temporal routing with mandatory raw/mask, and a causal raw TCN control."""
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .three_head_router import HierarchicalDecoupledRouter, DecompositionRouter
except ImportError:
    from three_head_router import HierarchicalDecoupledRouter, DecompositionRouter


class TemporalDecompositionRouter(DecompositionRouter):
    def __init__(self, reps, rep_ids, d=32, top_k=4, drop=.15, width=8, bins=8):
        super().__init__(len(reps),rep_ids,d,top_k,drop)
        if 'raw' not in reps or 'observed_fraction' not in reps or top_k<2:
            raise ValueError('Temporal routing requires raw, observed_fraction and top_k >= 2')
        self.register_buffer('mandatory',torch.tensor([reps.index('raw'),reps.index('observed_fraction')]))
        self.temporal = nn.Sequential(nn.Conv1d(1,width,5,padding=2),nn.GELU(),
            nn.Conv1d(width,width,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(bins))
        self.net = nn.Sequential(nn.Linear(len(reps)*(2+width*bins),d),nn.GELU(),
                                 nn.LayerNorm(d),nn.Linear(d,len(reps)))

    def forward(self,x):
        b,c,_,w = x.shape
        mean_abs = x.abs().mean((2,3)) @ self.rep_pool
        rms = (x.square().mean((2,3)) @ self.rep_pool).clamp_min(1e-12).sqrt()
        temporal = self.temporal(x.mean(2).reshape(b*c,1,w)).reshape(b,c,-1)
        temporal = torch.einsum('bcd,cr->brd',temporal,self.rep_pool)
        logits = self.net(torch.cat([mean_abs[:,:,None],rms[:,:,None],temporal],-1).flatten(1))
        if self.training and self.drop:
            keep = torch.rand_like(logits)>self.drop
            keep[:,self.mandatory] = True
            # Keep enough optional branches for a stable number of tokens.
            for row in range(b):
                missing = max(0,self.top_k-int(keep[row].sum()))
                if missing:
                    fallback = logits[row].masked_fill(keep[row],-torch.inf)
                    keep[row,fallback.topk(missing).indices] = True
            logits = logits.masked_fill(~keep,-torch.inf)
        optional = logits.clone();optional[:,self.mandatory] = -torch.inf
        mask = torch.zeros_like(logits,dtype=torch.bool)
        mask[:,self.mandatory] = True
        extra = self.top_k-len(self.mandatory)
        if extra:
            mask.scatter_(1,optional.topk(extra,dim=-1).indices,True)
        weights = torch.softmax(logits.masked_fill(~mask,-torch.inf),-1)
        # Mandatory inputs cannot vanish through softmax underflow or DropPath.
        floor = 1/self.n_reps
        weights = weights*(1-len(self.mandatory)*floor)
        weights[:,self.mandatory] += floor
        return weights


class TemporalHierarchicalRouter(HierarchicalDecoupledRouter):
    architecture = 'hierarchical_router_temporal_v2'
    def __init__(self,c,h,w,router_width=8,router_bins=8,**kwargs):
        super().__init__(c,h,w,**kwargs)
        self.router = TemporalDecompositionRouter(kwargs['reps'],kwargs['rep_ids'],
            d=kwargs.get('d',32),top_k=kwargs.get('top_k',4),drop=kwargs.get('rep_drop',.15),
            width=router_width,bins=router_bins)


class CausalConv1d(nn.Conv1d):
    def forward(self,x):
        return super().forward(F.pad(x,(self.dilation[0]*(self.kernel_size[0]-1),0)))


class TemporalResidualBlock(nn.Module):
    def __init__(self,d,kernel_size,dilation,dropout):
        super().__init__()
        self.conv1 = CausalConv1d(d,d,kernel_size,dilation=dilation)
        self.conv2 = CausalConv1d(d,d,kernel_size,dilation=dilation)
        self.norm1,self.norm2 = nn.LayerNorm(d),nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        z = self.conv1(x)
        z = self.dropout(F.gelu(self.norm1(z.transpose(1,2)).transpose(1,2)))
        z = self.conv2(z)
        z = self.dropout(F.gelu(self.norm2(z.transpose(1,2)).transpose(1,2)))
        return x+z


class CausalOnsetTCN(nn.Module):
    architecture = 'causal_onset_tcn_v1'
    router_balance_enabled = False

    def __init__(self,c,h,w,reps=None,rep_ids=None,fine_schema=None,d=32,levels=5,
                 kernel_size=3,dropout=.1,lag_scale_min=180.):
        super().__init__()
        if reps is None or rep_ids is None or 'raw' not in reps or 'observed_fraction' not in reps:
            raise ValueError('TCN requires explicit raw and observed_fraction channels')
        if lag_scale_min<=0 or levels<1 or kernel_size<2:
            raise ValueError('Invalid TCN horizon or receptive field')
        self.lag_scale_min = float(lag_scale_min)
        self.reps = list(reps)
        raw = (rep_ids==reps.index('raw')).nonzero(as_tuple=True)[0]
        mask = (rep_ids==reps.index('observed_fraction')).nonzero(as_tuple=True)[0]
        if len(raw)!=len(mask) or not len(raw):
            raise ValueError('Raw and mask channel counts differ')
        self.register_buffer('raw_channels',raw)
        self.register_buffer('mask_channels',mask)
        self.project = nn.Conv1d(3*len(raw),d,1)
        self.encoder = nn.Sequential(*[TemporalResidualBlock(d,kernel_size,2**i,dropout) for i in range(levels)])
        self.receptive_field = 1+2*(kernel_size-1)*(2**levels-1)
        if self.receptive_field<w:
            raise ValueError('TCN receptive field must cover the cached history width')
        self.context = nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.LayerNorm(d),nn.Dropout(dropout))
        self.objectness_head = nn.Linear(d,1)
        self.class_head = nn.Linear(d,2)
        self.lag_head = nn.Linear(d,1)
        self.fine_head = nn.ModuleDict({k:nn.Linear(d,len(v)) for k,v in (fine_schema or {}).items() if v})
        self.tokens_per_window = w

    def temporal_features(self,x):
        raw = x[:,self.raw_channels].mean(2)
        observed = x[:,self.mask_channels].mean(2).clamp(0,1)
        delta = F.pad(raw[:,:,1:]-raw[:,:,:-1],(1,0))
        valid_delta = F.pad(observed[:,:,1:]*observed[:,:,:-1],(1,0))
        inputs = torch.cat([raw*observed,observed,delta*valid_delta],1)
        return self.encoder(self.project(inputs))

    def forward(self,x):
        z = self.temporal_features(x)
        pooled = torch.cat([z[:,:,-1],z[:,:,-min(16,z.shape[-1]):].mean(-1),z.mean(-1)],-1)
        context = self.context(pooled)
        lag_normalized = self.lag_head(context).squeeze(-1).sigmoid()
        weights = x.new_zeros((len(x),len(self.reps)))
        weights[:,self.reps.index('raw')] = .5
        weights[:,self.reps.index('observed_fraction')] = .5
        return dict(objectness=self.objectness_head(context).squeeze(-1),
            classification=self.class_head(context),lag_normalized=lag_normalized,
            lag=lag_normalized*self.lag_scale_min,
            fine={k:head(context) for k,head in self.fine_head.items()},router=weights)


def model_factory(architecture):
    factories = {cls.architecture:cls for cls in [HierarchicalDecoupledRouter,TemporalHierarchicalRouter,CausalOnsetTCN]}
    if architecture not in factories:
        raise ValueError(f'Unsupported architecture: {architecture}')
    return factories[architecture]
