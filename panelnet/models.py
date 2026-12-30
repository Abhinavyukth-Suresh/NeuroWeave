"""Sequential models, lazy compilation and NumPy mini-batch training."""
from dataclasses import dataclass
import numpy as np
from . import activations, optimizers, losses
from .layers import Dense, Conv2D
from ._engine import Plan, _int

@dataclass
class History:
    history: dict

class Sequential:
    def __init__(self,*layers):
        if len(layers)==1 and isinstance(layers[0],(list,tuple)):
            layers=layers[0]
        self.layers=list(layers)
        self._compiled=None

    def add(self,layer):
        if self._compiled is not None:
            raise RuntimeError("add layers before compile")
        self.layers.append(layer)

    def compile(self,input_shape=None,*,optimizer=None,loss="mse",metrics=(),
                layout="auto",objective=None,seed=0):
        """Bind a fresh independent model. input_shape includes the batch axis."""
        flat=[]
        for layer in self.layers:
            flat.append(layer)
            if isinstance(layer,(Dense,Conv2D)) and layer.activation is not None:
                flat.append(activations.get(layer.activation))
        if not flat:
            raise ValueError("empty model")
        if objective is None:
            objective="training" if optimizer is not None else "inference"
        self._compiled=CompiledModel(flat,input_shape,optimizer,loss,metrics,layout,objective,seed)
        return self._compiled

    def __getattr__(self,key):
        if self._compiled is None:
            raise AttributeError(f"compile the model before accessing {key}")
        return getattr(self._compiled,key)

    def __call__(self,x,**kwargs):
        if self._compiled is None:
            raise RuntimeError("compile the model first")
        return self._compiled(x,**kwargs)

class CompiledModel:
    def __init__(self,layers,shape,optimizer,loss,metrics,layout,objective,seed):
        self.layers=layers
        self.optimizer=optimizers.get("sgd" if optimizer is None else optimizer)
        self.loss=losses.get(loss)
        self.metrics=(metrics,) if isinstance(metrics,str) else tuple(metrics)
        if set(self.metrics)-{"accuracy"}:
            raise ValueError("only accuracy is supported as an additional metric")
        self._options=(seed,layout,objective)
        self._rng=np.random.default_rng(seed)
        self._plan=None if shape is None else Plan(layers,shape,*self._options)
        self._tail=None

    def __getattr__(self,key):
        if self._plan is None:
            raise AttributeError(f"model has no concrete input shape yet ({key})")
        return getattr(self._plan,key)

    def _select(self,shape):
        if self._plan is None:
            self._plan=Plan(self.layers,shape,*self._options)
        if shape==self._plan.input_shape:
            return self._plan
        if shape[1:]!=self._plan.input_shape[1:]:
            raise ValueError(f"expected feature shape {self._plan.input_shape[1:]}")
        if self._tail is None or self._tail.input_shape!=shape:
            self._tail=Plan(self.layers,shape,*self._options)
        self._copy_weights(self._plan,self._tail)
        return self._tail

    @staticmethod
    def _copy_weights(src,dst):
        for name,arr in src.params.items():
            np.copyto(dst.params[name],arr)
        for name,arr in src.state.items():
            np.copyto(dst.state[name],arr)
        dst.sync()

    def __call__(self,x,*,training=False,copy=True):
        if self._plan is None:
            self._select(np.shape(x))
        return self._plan(x,training=training,copy=copy)

    def apply_gradients(self):
        self.optimizer.apply(self._plan)

    def load_weights(self,path):
        if self._plan is None:
            raise RuntimeError("supply input_shape to compile before loading weights")
        self._plan.load(path)
        self.optimizer.reset()

    def save_weights(self,path):
        self._plan.save(path)

    def _batch(self,x,y,train):
        p=self._select(x.shape)
        pred=p(x,training=train,copy=False)
        loss,grad=self.loss(y,pred)
        stats={"loss":float(loss)}
        if "accuracy" in self.metrics:
            if pred.shape[-1]==1:
                threshold=0 if getattr(self.loss,"from_logits",False) else 0.5
                correct=(pred>=threshold)==y
            else:
                labels=y.argmax(-1) if y.shape==pred.shape else y
                correct=pred.argmax(-1)==labels
            stats["accuracy"]=float(np.mean(correct))
        if train:
            p.backward(grad)
            self.optimizer.apply(p)
            if p is not self._plan:
                self._copy_weights(p,self._plan)
        return stats

    def train_on_batch(self,x,y):
        return self._batch(np.asarray(x,dtype="f"),np.asarray(y),True)

    def _epoch(self,x,y,batch_size,shuffle,train):
        x,y=np.asarray(x,dtype="f"),np.asarray(y)
        if not len(x) or len(y)!=len(x):
            raise ValueError("expected equal non-empty sample counts")
        size=_int(batch_size)
        indices=self._rng.permutation(len(x)) if shuffle else None
        totals={}
        for i in range(0,len(x),size):
            ix=slice(i,i+size) if indices is None else indices[i:i+size]
            xb=x[ix]
            for key,value in self._batch(xb,y[ix],train).items():
                totals[key]=totals.get(key,0)+len(xb)*value
        return {k:v/len(x) for k,v in totals.items()}

    def fit(self,x,y,*,batch_size=32,epochs=1,shuffle=True,validation_data=None,verbose=1):
        history={}
        for i in range(_int(epochs)):
            stats=self._epoch(x,y,batch_size,shuffle,True)
            if validation_data is not None:
                valid=self.evaluate(*validation_data,batch_size=batch_size)
                stats.update({"val_"+k:v for k,v in valid.items()})
            for key,value in stats.items():
                history.setdefault(key,[]).append(value)
            if verbose:
                print(f"Epoch {i+1}/{epochs}",*(f"{k}={v:.6g}" for k,v in stats.items()))
        return History(history)

    def evaluate(self,x,y,*,batch_size=32):
        return self._epoch(x,y,batch_size,False,False)

    def predict(self,x,*,batch_size=None):
        x=np.asarray(x,dtype="f")
        if not len(x):
            raise ValueError("empty input")
        if batch_size is None:
            batch_size=self._plan.input_shape[0] if self._plan is not None else len(x)
        size=_int(batch_size)
        if len(x)<=size:
            return self._select(x.shape)(x)
        return np.concatenate([self._select(x[i:i+size].shape)(x[i:i+size])
                               for i in range(0,len(x),size)])
