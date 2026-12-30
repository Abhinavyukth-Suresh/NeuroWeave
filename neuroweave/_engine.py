"""Compile a fixed-shape sequential model to a native FP32 operation tape."""
import ctypes as ct
from .layers import Dense, Conv2D, BatchNorm, Flatten, Activation, RNN, GRU, LSTM, Attention
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import math
import sys
import numpy as np

class _Op(ct.Structure):
    _fields_ = [(s,ct.c_int) for s in "kind m k n t u v mode".split()] + [
        (s,ct.c_void_p) for s in "x w b y dx dw db dy aux extra pack state ds next dn".split()]

_ext = {"darwin":".dylib","win32":".dll"}.get(sys.platform,".so")
_file = Path(__file__).resolve().parents[1]/"build"/("neuroweave"+_ext)
if not _file.exists():
    raise ImportError("Run python build.py at the project root before importing neuroweave")
_c = ct.CDLL(str(_file))
_c.nw_size.restype = ct.c_size_t
if _c.nw_size()!=ct.sizeof(_Op):
    raise ImportError("ABI mismatch. Rebuild the library.")
WIDTH = _c.nw_width()
for key, sig in {
    "nw_pack":[ct.POINTER(_Op)],
    "nw_linear":[ct.POINTER(_Op),ct.c_int,ct.c_int],
    "nw_run":[ct.POINTER(_Op),ct.c_int,ct.c_int,ct.c_int],
    "nw_sgd":[ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_float],
}.items():
    f=getattr(_c,key)
    f.argtypes=sig
    f.restype=None

_ACT = ["","relu","tanh","sigmoid","silu","gelu","softmax","leaky_relu"]
_LAYOUT = ["plain","tiled","packed4","packed8"]

def _int(x):
    if isinstance(x,bool) or not isinstance(x,(int,np.integer)) or not 0<x<2**30:
        raise ValueError(f"expected positive integer dimension, got {x!r}")
    return int(x)

def _check(shape):
    shape=tuple(map(_int,shape))
    if math.prod(shape)>=2**30:
        raise ValueError("tensor exceeds the native indexing limit")
    return shape

def _ptr(arr):
    return arr.ctypes.data

def _view(pair,key):
    return tuple(a[key] for a in pair)

class Plan:
    def __init__(self,layers,shape,seed,layout,objective):
        if layout not in ["auto",*_LAYOUT] or objective not in ("inference","training"):
            raise ValueError("invalid layout or objective")
        self.objective=objective
        self._rng=np.random.default_rng(seed)
        self._keep=[]
        self._zeros=[]
        self._ops=[]
        self.params={}
        self.grads={}
        self.state={}
        self._groups={}
        self.report={}
        self._ready=False
        self._input=x=self._buf(*shape)
        if len(x[0].shape)<2:
            raise ValueError("include batch and feature dimensions")
        self.input_shape=x[0].shape
        for idx,l in enumerate(layers):
            self._prefix=str(idx)+"."
            if isinstance(l,Dense):
                x=self._linear(x,_int(l.units))
            elif isinstance(l,Conv2D):
                x=self._conv(x,l)
            elif isinstance(l,Flatten):
                x=tuple(a.reshape(len(a),-1) for a in x)
            elif isinstance(l,BatchNorm):
                x=self._norm(x)
            elif isinstance(l,RNN):
                x=self._rnn(x,l)
            elif isinstance(l,Attention):
                x=self._attention(x,l)
            elif isinstance(l,Activation):
                if l.name not in _ACT[1:]:
                    raise ValueError(f"unknown activation {l.name}")
                if l.name=="relu" and self._ops and self._ops[-1].kind==1 and not self._ops[-1].t:
                    self._ops[-1].t=1
                else:
                    n=x[0].shape[-1]
                    x=self._op(2,x,self._buf(*x[0].shape),m=x[0].size//n,n=n,t=_ACT.index(l.name))
            else:
                raise TypeError(f"unsupported layer {l!r}")
        self._output=x
        self.output_shape=x[0].shape
        self._packed=[]
        self._tune(layout)
        self._tape=(_Op*len(self._ops))(*self._ops)
        self._updates=[(_ptr(p),_ptr(self.grads[k]),p.size) for k,p in self.params.items()]

    def _buf(self,*shape):
        shape=_check(shape)
        a=np.zeros(shape,np.float32)
        g=np.zeros_like(a)
        self._keep.extend((a,g))
        self._zeros.append(g)
        return a,g

    def _param(self,name,shape,init=0):
        a,g=self._buf(*shape)
        if init=="random":
            a[:]=self._rng.standard_normal(shape,dtype=np.float32)*np.sqrt(2/sum(shape))
        else:
            a.fill(init)
        key=self._prefix+name
        self.params[key],self.grads[key]=a,g
        return a,g

    def _op(self,kind,x,y,w=None,b=None,**fields):
        o=_Op(kind=kind)
        for key,pair in (("x",x),("w",w),("b",b),("y",y)):
            if pair is not None:
                setattr(o,key,_ptr(pair[0]))
                setattr(o,"d"+key,_ptr(pair[1]))
        for key,v in fields.items():
            if isinstance(v,np.ndarray):
                self._keep.append(v)
                v=_ptr(v)
            setattr(o,key,v)
        self._ops.append(o)
        return y

    def _linear(self,x,n,name="",weights=None):
        shape=x[0].shape
        k=shape[-1]
        if weights is None:
            weights=(self._param(name+"W",(k,n),"random"),self._param(name+"b",(n,)))
        y=self._buf(*shape[:-1],n)
        self._op(1,x,y,*weights,m=x[0].size//k,k=k,n=n)
        self._groups.setdefault(self._prefix+name+"W",[]).append(self._ops[-1])
        return y

    def _conv(self,x,l):
        B,H,W,C=x[0].shape
        K,S,F=map(_int,(l.kernel,l.stride,l.filters))
        p=0 if l.padding==0 else _int(l.padding)
        if max(H,W)+2*p>=2**30:
            raise ValueError("padding too large")
        if K!=1 or S!=1 or p:
            y=self._buf(B,(H+2*p-K)//S+1,(W+2*p-K)//S+1,C*K*K)
            x=self._op(4,x,y,m=B,k=H,n=W,t=C,u=K,v=S,mode=p)
        return self._linear(x,F)

    def _norm(self,x):
        n=x[0].shape[-1]
        state=np.stack([np.zeros(n,np.float32),np.ones(n,np.float32)])
        self.state[self._prefix+"stats"]=state
        return self._op(3,x,self._buf(*x[0].shape),self._param("scale",(n,),1),
                        self._param("bias",(n,)),n=n,m=x[0].size//n,state=state,
                        aux=np.empty(x[0].size+n,np.float32))

    def _swap(self,x):
        a,b,c=x[0].shape
        return self._op(5,x,self._buf(b,a,c),m=a,k=b,n=c)

    def _rnn(self,x,l):
        B,T,D=x[0].shape
        H=_int(l.units)
        G=4 if isinstance(l,LSTM) else 3 if isinstance(l,GRU) else 1
        inputs=self._linear(self._swap(x),G*H,"input.")
        weights=(self._param("hidden.W",(H,G*H),"random"),self._param("hidden.b",(G*H,)))
        hidden=self._buf(T+1,B,H)
        cells=self._buf(T+1,B,H) if G==4 else None
        for i in range(T):
            prev=_view(hidden,i)
            rec=self._linear(prev,G*H,"hidden.",weights)
            fields={}
            if cells is not None:
                fields=dict(state=cells[0][i],ds=cells[1][i],next=cells[0][i+1],dn=cells[1][i+1])
            self._op(6,_view(inputs,i),_view(hidden,i+1),rec,prev,m=B,n=H,t=G,
                     aux=np.empty((B,G,H),np.float32),**fields)
        if l.return_sequences:
            return self._swap(_view(hidden,slice(1,None)))
        return _view(hidden,-1)

    def _attention(self,x,l):
        B,T,D=x[0].shape
        h=_int(l.heads)
        if D%h:
            raise ValueError("heads must divide the embedding dimension")
        q,k,v=[self._linear(x,D,name+".") for name in ("q","k","v")]
        y=self._op(7,q,self._buf(B,T,D),k,v,m=B,k=T,n=D,t=h,u=int(bool(l.causal)),
                   aux=np.empty(_check((B,h,T,T)),np.float32))
        return self._linear(y,D,"out.")

    def _tune(self,layout):
        # Probe isolated products, never updating BN state or the actual input.
        for key,group in self._groups.items():
            first=group[0]
            m,k,n=first.m,first.k,first.n
            probe=_Op.from_buffer_copy(first)
            width=2*WIDTH
            w=np.empty(_check(((n+width-1)//width,k,width)),np.float32)
            x=self._rng.standard_normal((m,k),dtype=np.float32)
            y=np.empty((m,n),np.float32)
            probe.x,probe.y,probe.pack=map(_ptr,(x,y,w))
            _c.nw_pack(probe)
            reps=max(1,min(64,1500000//(m*n*k)))
            candidates=[0,1,2,3] if layout=="auto" else [_LAYOUT.index(layout)]
            timings={}
            probe.mode=0
            _c.nw_linear(probe,1,0)
            ref=y.copy()
            # One shared recurrent matrix is refreshed once per optimizer update.
            refresh=0
            if self.objective=="training":
                samples=[]
                for _ in range(7):
                    start=perf_counter_ns()
                    for _ in range(reps):
                        _c.nw_pack(probe)
                    samples.append((perf_counter_ns()-start)/reps)
                refresh=median(samples)/len(group)
            for mode in candidates:
                probe.mode=mode
                _c.nw_linear(probe,1,0)
                if not np.allclose(y,ref,rtol=2e-4,atol=2e-5):
                    raise RuntimeError(f"kernel mismatch at {key} mode {mode}")
                samples=[]
                for _ in range(5):
                    start=perf_counter_ns()
                    _c.nw_linear(probe,reps,0)
                    samples.append((perf_counter_ns()-start)/reps)
                timings[_LAYOUT[mode]]=(median(samples)+(refresh if mode>=2 else 0))/1e3
            choice=min(timings,key=timings.get)
            for op in group:
                op.mode=_LAYOUT.index(choice)
                if op.mode>=2:
                    op.pack=_ptr(w)
            if first.mode>=2:
                self._keep.append(w)
                self._packed.append(first)
            self.report[key]=dict(shape=(m,k,n),layout=choice,us=timings,uses=len(group),
                                  packed_bytes=w.nbytes if first.mode>=2 else 0)

    def sync(self):
        """Refresh packed copies after external in-place NumPy weight edits."""
        self._ready=False
        for op in self._packed:
            _c.nw_pack(op)

    def __call__(self,x,*,training=False,copy=True):
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=self.input_shape:
            raise ValueError(f"compiled for {self.input_shape}, received {x.shape}")
        np.copyto(self._input[0],x)
        _c.nw_run(self._tape,len(self._ops),int(bool(training)),0)
        self._ready=bool(training)
        y=self._output[0]
        return y.copy() if copy else y

    def backward(self,grad):
        """Compute parameter gradients and return a copy of the input gradient."""
        if not self._ready:
            raise RuntimeError("backward needs a fresh training=True forward")
        grad=np.asarray(grad,dtype=np.float32)
        if grad.shape!=self.output_shape:
            raise ValueError("wrong output gradient shape")
        for g in self._zeros:
            g.fill(0)
        np.copyto(self._output[1],grad)
        _c.nw_run(self._tape,len(self._ops),1,1)
        self._ready=False
        return self._input[1].copy()

    def step(self,lr=1e-3):
        """In-place SGD and one refresh per unique packed weight."""
        if self._ready:
            raise RuntimeError("call backward before step")
        for x,g,n in self._updates:
            _c.nw_sgd(x,g,n,lr)
        self.sync()

    def save(self,path):
        np.savez(path,**self.params,**self.state)

    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            target={**self.params,**self.state}
            if set(data.files)!=set(target) or any(data[k].shape!=a.shape or data[k].dtype!=a.dtype
                                                   for k,a in target.items()):
                raise ValueError("incompatible checkpoint")
            for k,a in target.items():
                np.copyto(a,data[k])
        self.sync()
