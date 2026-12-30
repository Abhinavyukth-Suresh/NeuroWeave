"""Single-thread end-to-end MLP comparison. All contenders reuse outputs."""
import os
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[k]="1"
from statistics import median
from time import perf_counter_ns
import json
import sys
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
import neuroweave as nw

def measure(functions,repeats):
    samples={k:[] for k in functions}
    for f in functions.values():
        for _ in range(4):
            f()
    names=list(functions)
    for i in range(15):
        for key in names[i%len(names):]+names[:i%len(names)]:
            f=functions[key]
            start=perf_counter_ns()
            for _ in range(repeats):
                f()
            samples[key].append((perf_counter_ns()-start)/repeats/1000)
    return {k:round(median(v),2) for k,v in samples.items()}

def mlp(batch):
    shape=(batch,256)
    x=np.random.default_rng(8).normal(size=shape).astype("f")
    model=nw.Sequential(nw.Dense(256),nw.Activation("relu"),nw.Dense(256),
                        nw.Activation("relu"),nw.Dense(128))
    start=perf_counter_ns()
    auto=model.compile(shape)
    compile_ms=(perf_counter_ns()-start)/1e6
    plans={s:model.compile(shape,layout=s) for s in ("plain","tiled","packed4","packed8")}
    plans["auto"]=auto
    params=auto.params
    a,b,c=[np.empty((batch,n),"f") for n in (256,256,128)]
    def numpy():
        np.matmul(x,params["0.W"],out=a)
        np.add(a,params["0.b"],out=a)
        np.maximum(a,0,out=a)
        np.matmul(a,params["2.W"],out=b)
        np.add(b,params["2.b"],out=b)
        np.maximum(b,0,out=b)
        np.matmul(b,params["4.W"],out=c)
        np.add(c,params["4.b"],out=c)
        return c
    def repack():
        p=plans["packed8"]
        p.sync()
        return p(x,copy=False)
    functions={s:(lambda p=p:p(x,copy=False)) for s,p in plans.items()}
    functions.update(repack8=repack,numpy=numpy)
    ref=numpy().copy()
    for f in functions.values():
        np.testing.assert_allclose(f(),ref,rtol=3e-4,atol=2e-5)
    result=measure(functions,max(2,64//batch))
    return dict(batch=batch,compile_ms=round(compile_ms,2),inference_us=result,report=auto.report)

def training():
    # Identical training batches, including input gradients, SGD and refresh.
    x=np.random.default_rng(1).normal(size=(32,256)).astype("f")
    target=x[:,:128]
    model=nw.Sequential(nw.Dense(256),nw.Activation("relu"),nw.Dense(128))
    plans={s:model.compile(x.shape,layout=s,objective="training")
           for s in ("plain","tiled","packed8","auto")}
    def train(p):
        y=p(x,training=True,copy=False)
        p.backward((y-target)*(2/y.size))
        p.step(0.001)
    params={k:v.copy() for k,v in plans["auto"].params.items()}
    w,b,v,c=params.values()
    def numpy():
        a=np.maximum(x@w+b,0)
        y=a@v+c
        g=(y-target)*(2/y.size)
        h=(g@v.T)*(a>0)
        dx=h@w.T
        dw,db,dv,dc=x.T@h,h.sum(0),a.T@g,g.sum(0)
        for t,d in ((w,dw),(b,db),(v,dv),(c,dc)):
            t-=0.001*d
        return dx
    functions={s:(lambda p=p:train(p)) for s,p in plans.items()}
    functions["numpy"]=numpy
    result=measure(functions,4)
    for plan in plans.values():
        for k,value in params.items():
            np.testing.assert_allclose(plan.params[k],value,atol=3e-5,rtol=3e-4)
    return dict(step_us=result,report=plans["auto"].report)

def other():
    examples={
        "conv_bn":((4,28,28,3),[nw.Conv2D(32,3,1,1),nw.BatchNorm(),nw.Activation("relu")]),
        "gru":((8,32,64),[nw.GRU(64)]),
        "lstm":((8,32,64),[nw.LSTM(64)]),
        "rnn":((8,32,64),[nw.RNN(64)]),
        "attention":((4,64,128),[nw.Attention(4,True)])}
    out={}
    for key,(shape,layers) in examples.items():
        x=np.random.default_rng(42).normal(size=shape).astype("f")
        model=nw.Sequential(*layers)
        plans={s:model.compile(shape,layout=s) for s in ("plain","packed8","auto")}
        funcs={s:(lambda p=p:p(x,copy=False)) for s,p in plans.items()}
        for f in funcs.values():
            np.testing.assert_allclose(f(),funcs["plain"](),atol=2e-5,rtol=3e-4)
        out[key]=dict(shape=shape,inference_us=measure(funcs,3))
    return out

if __name__=="__main__":
    with threadpool_limits(limits=1):
        info=[i for i in threadpool_info() if i["user_api"]=="blas"]
        if len(info)!=1 or info[0]["internal_api"]!="openblas" or info[0]["num_threads"]!=1:
            sys.exit("Use a NumPy build with single-thread OpenBLAS for this comparison.")
        results=dict(width=nw.WIDTH,numpy=np.__version__,openblas=info[0]["version"],
                     mlp=[mlp(m) for m in (1,8,32,128,512)],training=training(),other=other())
        print(json.dumps(results,indent=2))
