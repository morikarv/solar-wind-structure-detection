"""Memory-mapped windows and reproducible background/SIR/ICME batch strata."""
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


class CachedDataset(Dataset):
    def __init__(self, directory, split, coarse_to_id, fine_schema, indices=None):
        directory = Path(directory)
        self.x = np.load(directory/f'{split}.npy',mmap_mode='r')
        metadata = pd.read_parquet(directory/f'{split}_meta.parquet')
        self.indices = np.arange(len(metadata)) if indices is None else np.asarray(indices,dtype=int)
        self.m = metadata.iloc[self.indices].reset_index(drop=True)
        if len(self.x)!=len(metadata):
            raise ValueError('Feature/metadata row count differs')
        fine_to_id = {parent:{name:i for i,name in enumerate(names)} for parent,names in fine_schema.items()}
        self.coarse = torch.tensor([coarse_to_id[str(x)] for x in self.m.coarse_label])
        self.eventness = torch.tensor(self.m.eventness.to_numpy(),dtype=torch.float32)
        if not torch.all((self.eventness==0)|(self.eventness==1)):
            raise ValueError('Cache eventness must be binary')
        self.lag = torch.tensor(self.m.lag_s.to_numpy()/60,dtype=torch.float32)
        self.fine_parent = self.coarse.clone()
        self.fine_id = torch.tensor([fine_to_id.get(str(c),{}).get(str(f).upper(),-1)
            for c,f in zip(self.m.coarse_label,self.m.fine_label)],dtype=torch.long)

    def __len__(self):
        return len(self.m)

    def __getitem__(self,index):
        x = torch.from_numpy(np.array(self.x[self.indices[index]],dtype=np.float32,copy=True))
        return x,self.coarse[index],self.lag[index],self.fine_parent[index],self.fine_id[index],self.eventness[index]


class StratifiedBatchSampler(Sampler):
    """Fixed batch counts; shuffle each stratum without replacement until exhausted.

    Strata follow the *recent-onset target*: pre-onset/late windows are negative
    even when their catalog coarse label describes a surrounding physical event.
    Stateful with num_workers=0: resumption restores pool positions and RNG.
    """
    def __init__(self, coarse, eventness, counts=None, seed=42):
        labels = torch.where(torch.as_tensor(eventness).bool(),torch.as_tensor(coarse),0).long()
        self.counts = {int(k):int(v) for k,v in (counts or {0:6,1:1,2:1}).items()}
        if set(self.counts)!={0,1,2} or min(self.counts.values())<1:
            raise ValueError('Require positive batch counts for background, SIR and ICME')
        if not torch.isin(labels,torch.tensor([0,1,2])).all():
            raise ValueError('Unsupported stratum label')
        self.pools = {k:torch.where(labels==k)[0] for k in self.counts}
        if any(len(self.pools[k])<self.counts[k] for k in self.counts):
            raise ValueError('Each stratum must contain at least its per-batch count')
        self.generator = torch.Generator().manual_seed(seed)
        self.orders = {k:torch.empty(0,dtype=torch.long) for k in self.counts}
        self.positions = {k:0 for k in self.counts}
        self.remaining = 0
        self.signature = dict(counts=self.counts,labels_sha256=sha256(labels.numpy().tobytes()).hexdigest(),seed=seed)

    def __len__(self):
        return max(ceil(len(self.pools[k])/n) for k,n in self.counts.items())

    def __iter__(self):
        if not self.remaining:
            self.remaining = len(self)
        while self.remaining:
            batch = []
            for key,count in self.counts.items():
                selected = []
                while len(selected)<count:
                    if self.positions[key]>=len(self.orders[key]):
                        self.orders[key] = self.pools[key][torch.randperm(len(self.pools[key]),generator=self.generator)]
                        self.positions[key] = 0
                    take = min(count-len(selected),len(self.orders[key])-self.positions[key])
                    chosen = self.orders[key][self.positions[key]:self.positions[key]+take].tolist()
                    self.positions[key] += take
                    # At a pool boundary do not repeat a row inside one batch.
                    selected.extend(i for i in chosen if i not in selected)
                batch.extend(selected)
            batch = torch.tensor(batch)[torch.randperm(len(batch),generator=self.generator)].tolist()
            self.remaining -= 1
            yield batch

    def state_dict(self):
        return dict(signature=self.signature,generator=self.generator.get_state(),
                    orders=dict(self.orders),positions=dict(self.positions),remaining=self.remaining)

    def load_state_dict(self,state):
        if state['signature']!=self.signature:
            raise ValueError('Sampler strata or seed changed')
        self.generator.set_state(state['generator'].cpu())
        self.orders = {int(k):v.cpu() for k,v in state['orders'].items()}
        self.positions = {int(k):v for k,v in state['positions'].items()}
        self.remaining = state['remaining']

    def objectness_weights(self, coarse, eventness, target_event_prior=None):
        labels = torch.where(torch.as_tensor(eventness).bool(),torch.as_tensor(coarse),0).long()
        target = torch.bincount(labels,minlength=3).double()/len(labels)
        if target_event_prior is not None:
            if not 0<target_event_prior<1:
                raise ValueError('target_event_prior must be in (0,1)')
            target[1:] *= target_event_prior/target[1:].sum()
            target[0] = 1-target_event_prior
        sampled = torch.tensor([self.counts[k] for k in range(3)],dtype=torch.float64)
        sampled /= sampled.sum()
        return (target/sampled).tolist()
