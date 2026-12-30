"""Loss objects return (scalar mean, derivative with respect to predictions)."""
import numpy as np

def _target(y,p):
    y=np.asarray(y,dtype=np.float32)
    if y.shape!=p.shape:
        raise ValueError(f"expected targets shaped {p.shape}, got {y.shape}")
    return y

class MeanSquaredError:
    def __call__(self,y,p):
        d=p-_target(y,p)
        return float(np.mean(d*d)),d*(2/d.size)

class MeanAbsoluteError:
    def __call__(self,y,p):
        d=p-_target(y,p)
        return float(np.mean(np.abs(d))),np.sign(d)/d.size

class BinaryCrossentropy:
    def __init__(self,from_logits=False):
        self.from_logits=from_logits

    def __call__(self,y,p):
        y=_target(y,p)
        if self.from_logits:
            loss=np.logaddexp(0,p)-y*p
            return float(loss.mean()),(np.exp(-np.logaddexp(0,-p))-y)/p.size
        q=np.clip(p,1e-7,1-1e-7)
        return float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),(q-y)/(q*(1-q)*p.size)

class CategoricalCrossentropy:
    sparse=False
    def __init__(self,from_logits=False):
        self.from_logits=from_logits

    def __call__(self,y,p):
        flat=p.reshape(-1,p.shape[-1])
        n=len(flat)
        if self.sparse:
            y=np.asarray(y)
            if y.shape!=p.shape[:-1] or y.dtype.kind not in "iu" or y.min()<0 or y.max()>=p.shape[-1]:
                raise ValueError("expected integer class indices for each prediction")
            idx=(np.arange(n),y.reshape(-1))
        else:
            y=_target(y,p).reshape(flat.shape)
        if self.from_logits:
            a=flat-flat.max(1,keepdims=True)
            z=np.exp(a)
            total=z.sum(1,keepdims=True)
            logp=a-np.log(total)
            g=z/total
            if self.sparse:
                g[idx]-=1
            else:
                g=g*y.sum(1,keepdims=True)-y
        else:
            q=np.clip(flat,1e-7,1)
            logp=np.log(q)
            if self.sparse:
                g=np.zeros_like(flat)
                g[idx]=-1/q[idx]
            else:
                g=-y/q
        loss=-logp[idx].mean() if self.sparse else -(logp*y).sum()/n
        return float(loss),g.reshape(p.shape)/n

class SparseCategoricalCrossentropy(CategoricalCrossentropy):
    sparse=True

def get(value):
    if callable(value):
        return value
    choices={"mse":MeanSquaredError,"mae":MeanAbsoluteError,
             "binary_crossentropy":BinaryCrossentropy,
             "categorical_crossentropy":CategoricalCrossentropy,
             "sparse_categorical_crossentropy":SparseCategoricalCrossentropy}
    if value not in choices:
        raise ValueError("unknown loss")
    return choices[value]()
