import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroweave import Sequential, Dense, Activation, BatchNorm, GRU, LSTM, Conv2D

class Tests(unittest.TestCase):
    def test_train(self):
        rng=np.random.default_rng(43)
        x=rng.normal(size=(23,9)).astype("f")
        target=x[:,:2]
        p=Sequential(Dense(2)).compile(x.shape,layout="packed4",objective="training")
        loss=[]
        for _ in range(100):
            diff=p(x,training=True)-target
            loss.append(np.mean(diff**2))
            p.backward(2*diff/diff.size)
            p.step(0.1)
        self.assertLess(loss[-1],loss[0]*0.02)
        with self.assertRaises(RuntimeError):
            p.backward(diff)

    def test_layout(self):
        for m,k,n in [(1,1,1),(2,64,31),(7,33,32),(8,111,34),(17,13,99)]:
            x=np.random.default_rng(7).normal(size=(m,k)).astype("f")
            for layout in ["plain","tiled","packed4","packed8","auto"]:
                p=Sequential(Dense(n),Activation("relu")).compile(x.shape,layout=layout)
                p.params["0.W"]*=2
                p.sync()
                ref=np.maximum(x@p.params["0.W"]+p.params["0.b"],0)
                np.testing.assert_allclose(p(x),ref,rtol=1e-4,atol=5e-6)

    def test_checkpoint(self):
        model=Sequential(GRU(9),BatchNorm(),LSTM(5,False))
        x=np.ones((3,4,8),"f")
        p=model.compile(x.shape,layout="packed8")
        p(x,training=True)
        y=p(x)
        self.assertEqual(y.shape,(3,5))
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"model.npz"
            p.save(file)
            q=model.compile(x.shape,seed=7,layout="plain")
            q.load(file)
            np.testing.assert_allclose(q(x),y,atol=1e-5)

    def test_pointwise(self):
        x=np.ones((2,4,3,7),"f")
        p=Sequential(Conv2D(6,1)).compile(x.shape)
        np.testing.assert_allclose(p(x),x@p.params["0.W"],atol=1e-6)

if __name__=="__main__":
    unittest.main()
