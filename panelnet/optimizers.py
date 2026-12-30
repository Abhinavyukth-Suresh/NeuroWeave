"""Per-parameter NumPy state, with native update loops."""
import ctypes as ct
import numpy as np
from ._engine import _c, _ptr

_c.pn_update.restype=None
_c.pn_update.argtypes=[ct.c_void_p]*4+[ct.c_size_t,ct.c_int]+[ct.c_float]*7+[ct.c_int]

class Optimizer:
    def __init__(self,kind,learning_rate,b1=0.,b2=0.,epsilon=1e-8,decay=0.,nesterov=False):
        if not (np.isfinite([learning_rate,b1,b2,epsilon,decay]).all()
                and learning_rate>=0 and 0<=b1<1 and 0<=b2<1 and epsilon>0 and decay>=0):
            raise ValueError("invalid optimizer hyperparameters")
        self.kind,self.learning_rate=kind,learning_rate
        self.b1,self.b2,self.epsilon,self.decay=b1,b2,epsilon,decay
        self.nesterov=bool(nesterov)
        self.reset()

    def reset(self):
        self.iterations=0
        self._state={}

    def apply(self,model):
        """Apply the last gradients. Use a separate optimizer for each model."""
        if model._ready:
            raise RuntimeError("call backward before applying gradients")
        if self.kind==0 and self.b1==0:
            model.step(self.learning_rate)
            self.iterations+=1
            return
        if not self._state:
            self._state={key:(np.zeros_like(p),np.zeros_like(p)) for key,p in model.params.items()}
        if set(model.params)!=set(self._state):
            raise ValueError("optimizer belongs to a different parameter set")
        for key,p in model.params.items():
            g=model.grads[key]
            m,v=self._state[key]
            if (p.shape!=m.shape or g.shape!=p.shape or
                any(a.dtype!=np.float32 or not a.flags.c_contiguous or
                    not a.flags.aligned or not a.flags.writeable for a in (p,g))):
                raise ValueError("parameter or gradient storage changed")
        t=self.iterations+1
        for key,p in model.params.items():
            m,v=self._state[key]
            _c.pn_update(_ptr(p),_ptr(model.grads[key]),_ptr(m),_ptr(v),p.size,
                         self.kind,self.learning_rate,self.b1,self.b2,self.epsilon,
                         self.decay,1-self.b1**t,1-self.b2**t,self.nesterov)
        self.iterations=t
        model.sync()

class SGD(Optimizer):
    def __init__(self,learning_rate=0.01,momentum=0.,nesterov=False):
        if nesterov and momentum<=0:
            raise ValueError("Nesterov requires momentum")
        super().__init__(0,learning_rate,b1=momentum,nesterov=nesterov)

class Adagrad(Optimizer):
    def __init__(self,learning_rate=0.01,epsilon=1e-10):
        super().__init__(1,learning_rate,epsilon=epsilon)

class RMSprop(Optimizer):
    def __init__(self,learning_rate=0.001,rho=0.99,momentum=0.,epsilon=1e-8):
        super().__init__(2,learning_rate,momentum,rho,epsilon)

class Adam(Optimizer):
    def __init__(self,learning_rate=0.001,beta_1=0.9,beta_2=0.999,epsilon=1e-8):
        super().__init__(3,learning_rate,beta_1,beta_2,epsilon)

class AdamW(Optimizer):
    def __init__(self,learning_rate=0.001,beta_1=0.9,beta_2=0.999,epsilon=1e-8,weight_decay=0.01):
        super().__init__(4,learning_rate,beta_1,beta_2,epsilon,weight_decay)

def get(value):
    if isinstance(value,Optimizer):
        return value
    choices={cls.__name__.lower():cls for cls in (SGD,Adagrad,RMSprop,Adam,AdamW)}
    if isinstance(value,str) and value.lower() in choices:
        return choices[value.lower()]()
    raise ValueError("unknown optimizer")
