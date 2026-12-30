"""A synthetic nonlinear regression example. No datasets or PyTorch required."""
import numpy as np
from neuroweave import Sequential, Dense, Activation

rng=np.random.default_rng(22)
x=rng.standard_normal((64,32),dtype=np.float32)
target=np.tanh(x[:,:4]+0.4*x[:,4:8])
net=Sequential(Dense(64),Activation("tanh"),Dense(4))
p=net.compile(x.shape,objective="training",seed=3)
print("Chosen layouts:",{k:v["layout"] for k,v in p.report.items()})
for i in range(301):
    pred=p(x,training=True)
    err=pred-target
    if i%100==0:
        print(i,"MSE",float(np.mean(err**2)))
    p.backward((2/err.size)*err)
    p.step(lr=0.08)
p.save("build/regression.npz")
print("Final MSE",np.mean((p(x)-target)**2))
