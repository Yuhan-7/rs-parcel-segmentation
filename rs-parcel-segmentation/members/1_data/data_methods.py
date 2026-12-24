import numpy as np
import torch
from PIL import Image
from pathlib import Path
from torch.utils.data import Sampler


def coverage(root, items):
    values = []
    for i, (_, label) in enumerate(items):
        with Image.open(Path(root) / label) as im:
            y = np.asarray(im)
            if y.ndim != 2 or not np.isin(y, [0,1,2,3,255]).all():
                raise ValueError(f'Invalid mask: {label}')
            values.append(np.count_nonzero(y < 4) / y.size)
        if (i+1)%10000 == 0:
            print(f'Coverage: {i+1}/{len(items)}', flush=True)
    return torch.tensor(values, dtype=torch.float64)

class CoverageSampler(Sampler):
    def __init__(self, ratios, seed=5):
        self.weights = (ratios + .01).sqrt()
        self.generator = torch.Generator().manual_seed(seed)
    def __len__(self):
        return len(self.weights)
    def __iter__(self):
        return iter(torch.multinomial(self.weights, len(self), replacement=True, generator=self.generator).tolist())

class SegCutMix:
    def __init__(self, seed=5, probability=.5, beta=1.):
        self.rng = np.random.default_rng(seed)
        self.p = probability
        self.beta = beta
    def __call__(self, x, y):
        b, _, h, w = x.shape
        if b < 2 or self.rng.random() >= self.p:
            return x, y
        lam = self.rng.beta(self.beta, self.beta)
        rw, rh = int(w*np.sqrt(1-lam)), int(h*np.sqrt(1-lam))
        cx, cy = self.rng.integers(w), self.rng.integers(h)
        x1,x2 = max(0,cx-rw//2), min(w,cx+(rw+1)//2)
        y1,y2 = max(0,cy-rh//2), min(h,cy+(rh+1)//2)
        # Random cyclic pairing, no self donors; clone RHS before assignment.
        order = torch.as_tensor(self.rng.permutation(b), device=x.device)
        donor = torch.empty_like(order)
        donor[order] = order.roll(1)
        x = x.clone(); y = y.clone()
        x[:,:,y1:y2,x1:x2] = x[donor,:,y1:y2,x1:x2].clone()
        y[:,y1:y2,x1:x2] = y[donor,y1:y2,x1:x2].clone()
        return x,y
