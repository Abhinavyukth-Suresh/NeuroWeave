import unittest
import numpy as np
import torch
from neuroweave import Sequential, Dense, optimizers as o, losses
import torch.nn.functional as F

class Updates(unittest.TestCase):
    def test_multi_step(self):
        lr=0.01
        for opt,cls,kw in [(o.SGD(lr),torch.optim.SGD,{}),
            (o.SGD(lr,0.85,True),torch.optim.SGD,dict(momentum=0.85,nesterov=True)),
            (o.Adagrad(lr),torch.optim.Adagrad,{}),
            (o.Adam(lr),torch.optim.Adam,{}),
            (o.AdamW(lr),torch.optim.AdamW,{}),
            (o.RMSprop(lr,momentum=0.4),torch.optim.RMSprop,dict(momentum=0.4))]:
            with self.subTest(name=cls.__name__):
                p=Sequential(Dense(7)).compile((3,13),optimizer=opt,layout="packed4")
                ref=[torch.tensor(a.copy()) for a in p.params.values()]
                optimizer=cls(ref,lr=lr,**kw)
                rng=np.random.default_rng(17)
                for step in range(20):
                    for a,g in zip(ref,p.grads.values()):
                        g[:]=rng.normal(size=g.shape)
                        a.grad=torch.tensor(g)
                    optimizer.step()
                    p.apply_gradients()
                for actual,expected in zip(p.params.values(),ref):
                    np.testing.assert_allclose(actual,expected.numpy(),atol=4e-6,rtol=5e-5)

    def test_losses(self):
        rng=np.random.default_rng(91)
        x=rng.normal(size=(13,5)).astype("f")
        y=rng.integers(0,5,13,dtype=np.int64)
        for obj,fn,target in [(losses.SparseCategoricalCrossentropy(True),F.cross_entropy,y),
            (losses.CategoricalCrossentropy(True),F.cross_entropy,np.eye(5,dtype="f")[y]),
            (losses.BinaryCrossentropy(True),F.binary_cross_entropy_with_logits,(x>0).astype("f")),
            (losses.MeanSquaredError(),F.mse_loss,x*2),
            (losses.MeanAbsoluteError(),F.l1_loss,x*2)]:
            value,grad=obj(target,x)
            a=torch.tensor(x,requires_grad=True)
            loss=fn(a,torch.tensor(target))
            loss.backward()
            self.assertAlmostEqual(value,loss.item(),places=5)
            np.testing.assert_allclose(grad,a.grad.numpy(),atol=1e-6)
