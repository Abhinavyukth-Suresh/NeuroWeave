"""Optional matched inference benchmark against CPU PyTorch eager modules."""
from benchmark import measure, nw, np, json
import torch
from torch import nn

torch.set_num_threads(1)

@torch.inference_mode()
def compare(key):
    if key=="ConvBN":
        shape=(4,28,28,3)
        layers=[nw.Conv2D(32,3,1,1),nw.BatchNorm(),nw.Activation("relu")]
        net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU())
    elif key=="Attention":
        shape=(4,64,128)
        layers=[nw.Attention(4,causal=False)]
        net=nn.MultiheadAttention(128,4,batch_first=True)
    else:
        shape=(8,32,64)
        layers=[getattr(nw,key)(64)]
        net=getattr(nn,key)(64,64,batch_first=True)
    x=np.random.default_rng(71).normal(size=shape).astype("f")
    tx=torch.from_numpy(x)
    plan=nw.Sequential(*layers).compile(shape)
    def w(name):
        return torch.from_numpy(plan.params["0."+name])
    net.eval()
    if key=="ConvBN":
        net[0].weight.copy_(w("W").view(3,3,3,32).permute(3,2,0,1))
        net[0].bias.copy_(w("b"))
        net.to(memory_format=torch.channels_last)
        tx=tx.permute(0,3,1,2)
        def run():
            return net(tx).permute(0,2,3,1)
    elif key=="Attention":
        net.in_proj_weight.copy_(torch.cat([w(s+".W").T for s in "qkv"]))
        net.in_proj_bias.copy_(torch.cat([w(s+".b") for s in "qkv"]))
        net.out_proj.weight.copy_(w("out.W").T)
        net.out_proj.bias.copy_(w("out.b"))
        def run():
            return net(tx,tx,tx,need_weights=False)[0]
    else:
        net.weight_ih_l0.copy_(w("input.W").T)
        net.weight_hh_l0.copy_(w("hidden.W").T)
        net.bias_ih_l0.copy_(w("input.b"))
        net.bias_hh_l0.copy_(w("hidden.b"))
        def run():
            return net(tx)[0]
    np.testing.assert_allclose(plan(x),run().numpy(),rtol=5e-4,atol=2e-5)
    return dict(shape=shape,inference_us=measure({"neuroweave":lambda:plan(x),"torch":run},3))

if __name__=="__main__":
    from statistics import median
    results={}
    for key in ["RNN","GRU","LSTM","Attention","ConvBN"]:
        data=compare(key)
        runs=[data["inference_us"]]+[compare(key)["inference_us"] for _ in range(2)]
        data["runs_us"]=runs
        data["inference_us"]={s:median(v[s] for v in runs) for s in ("neuroweave","torch")}
        results[key]=data
    print(json.dumps(dict(torch=torch.__version__,results=results),indent=2))
