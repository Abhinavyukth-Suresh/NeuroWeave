"""Optional independent reference suite. Requires a CPU build of PyTorch."""
import unittest
import numpy as np
import torch
import torch.nn.functional as F
import neuroweave as nw

torch.set_num_threads(1)

class Reference(unittest.TestCase):
    def check(self,layers,shape,fn,layout="packed8"):
        rng=np.random.default_rng(17)
        x=rng.normal(size=shape).astype("f")
        p=nw.Sequential(*layers).compile(shape,seed=41,layout=layout)
        # Nonzero gate biases exercise the reset-after GRU equations.
        for key,arr in p.params.items():
            if key.endswith(".b"):
                arr[:]=rng.normal(size=arr.shape)*0.12
        p.sync()
        a=torch.tensor(x,requires_grad=True)
        weights={k:torch.tensor(v,requires_grad=True) for k,v in p.params.items()}
        ref=fn(a,weights)
        y=p(x,training=True)
        g=rng.normal(size=y.shape).astype("f")
        ref.backward(torch.tensor(g))
        dx=p.backward(g)
        def close(value,target,key):
            np.testing.assert_allclose(value,target.detach().numpy(),rtol=3e-4,atol=3e-5,err_msg=key)
        close(y,ref,"output")
        close(dx,a.grad,"input")
        for key,w in weights.items():
            close(p.grads[key],w.grad,key)
        p.step(0.01)
        updated={k:w-0.01*w.grad for k,w in weights.items()}
        close(p(x,training=True),fn(a,updated),"post-update output")

    def test_conv_bn(self):
        def reference(x,w):
            kernel=w["0.W"].view(3,3,3,7).permute(3,2,0,1)
            z=F.conv2d(x.permute(0,3,1,2),kernel,w["0.b"],stride=2,padding=1)
            z=F.batch_norm(z,None,None,w["1.scale"],w["1.bias"],training=True)
            return z.permute(0,2,3,1).relu().flatten(1)@w["4.W"]+w["4.b"]
        self.check([nw.Conv2D(7,3,2,1),nw.BatchNorm(),nw.Activation("relu"),
                    nw.Flatten(),nw.Dense(5)],(3,7,8,3),reference)

    def test_rnn(self):
        for kind in (nw.RNN,nw.GRU,nw.LSTM):
            def reference(x,w):
                ctor=getattr(torch.nn,kind.__name__)
                r=ctor(5,7,batch_first=True)
                mapping={"weight_ih_l0":w["0.input.W"].T,"weight_hh_l0":w["0.hidden.W"].T,
                         "bias_ih_l0":w["0.input.b"],"bias_hh_l0":w["0.hidden.b"]}
                return torch.func.functional_call(r,mapping,(x,))[0]
            with self.subTest(kind=kind):
                self.check([kind(7)],(3,5,5),reference)

    def test_vector_gates(self):
        for kind in (nw.RNN,nw.GRU,nw.LSTM):
            def reference(x,w):
                r=getattr(torch.nn,kind.__name__)(33,35,batch_first=True)
                mapping={"weight_ih_l0":w["0.input.W"].T,"weight_hh_l0":w["0.hidden.W"].T,
                         "bias_ih_l0":w["0.input.b"],"bias_hh_l0":w["0.hidden.b"]}
                return torch.func.functional_call(r,mapping,(x,))[0][:,-1]
            self.check([kind(35,False)],(13,7,33),reference)

    def test_vector_attention(self):
        def reference(x,w):
            q,k,v=[(x@w["0."+s+".W"]+w["0."+s+".b"]).view(2,33,2,32).transpose(1,2)
                   for s in ("q","k","v")]
            out=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            return out.transpose(1,2).reshape(2,33,64)@w["0.out.W"]+w["0.out.b"]
        self.check([nw.Attention(2,True)],(2,33,64),reference)

    def test_attention(self):
        for causal in [True,False]:
            def reference(x,w):
                q,k,v=[(x@w["0."+s+".W"]+w["0."+s+".b"]).view(2,7,3,4).transpose(1,2)
                       for s in ("q","k","v")]
                out=F.scaled_dot_product_attention(q,k,v,is_causal=causal)
                return out.transpose(1,2).reshape(2,7,12)@w["0.out.W"]+w["0.out.b"]
            self.check([nw.Attention(3,causal)],(2,7,12),reference)

    def test_activations(self):
        for name,fn in [("tanh",torch.tanh),("relu",F.relu),("silu",F.silu),
                        ("leaky_relu",F.leaky_relu),("sigmoid",torch.sigmoid),
                        ("gelu",F.gelu),("softmax",lambda x:x.softmax(-1))]:
            self.check([nw.Activation(name)],(4,17),lambda x,w:fn(x))

    def test_layouts(self):
        for layout in ["plain","tiled","packed4","packed8","auto"]:
            self.check([nw.Dense(71),nw.Activation("relu"),nw.Dense(33)],(19,47),
                       lambda x,w:(x@w["0.W"]+w["0.b"]).relu()@w["2.W"]+w["2.b"],layout)

if __name__=="__main__":
    unittest.main()
