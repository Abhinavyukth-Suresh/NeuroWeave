import unittest
import numpy as np
import neuroweave as nw
from neuroweave import layers, activations, optimizers, losses

class Framework(unittest.TestCase):
    def test_remainder(self):
        rng=np.random.default_rng(77)
        x=rng.normal(size=(45,5)).astype("f")
        y=(x[:,0]>0).astype(np.int64)
        model=nw.models.Sequential()
        model.add(layers.Dense(16,activation=activations.relu))
        model.add(layers.Dense(2))
        model.compile(optimizer=optimizers.Adam(0.02),
                      loss=losses.SparseCategoricalCrossentropy(True),
                      metrics=["accuracy"],layout="packed8")
        history=model.fit(x,y,epochs=14,batch_size=11,validation_data=(x,y),verbose=0)
        self.assertEqual(model.optimizer.iterations,70)
        self.assertGreater(history.history["val_accuracy"][-1],0.9)
        np.testing.assert_allclose(model.predict(x),model.predict(x,batch_size=45),atol=1e-5)
        self.assertGreater(model.evaluate(x,y)["accuracy"],0.9)

    def test_manual_optimizers(self):
        x=np.ones((4,3),"f")
        for name in ("sgd","adagrad","rmsprop","adam","adamw"):
            p=nw.Sequential([layers.Dense(2)]).compile(x.shape,optimizer=name)
            old=p(x,training=True)
            p.backward(old)
            p.apply_gradients()
            self.assertLess(np.linalg.norm(p(x)),np.linalg.norm(old))

    def test_stable_losses(self):
        pred=np.array([[1000,-1000],[-1000,1000]],"f")
        for loss,target in [(losses.BinaryCrossentropy(True),np.eye(2)),
                            (losses.CategoricalCrossentropy(True),np.eye(2)),
                            (losses.SparseCategoricalCrossentropy(True),np.array([0,1]))]:
            value,g=loss(target,pred)
            self.assertAlmostEqual(value,0)
            np.testing.assert_allclose(g,0,atol=1e-6)

    def test_sequence(self):
        m=nw.Sequential([layers.GRU(8),layers.MultiHeadAttention(2),
                         layers.LSTM(9,False),layers.Dense(1,activation="sigmoid")])
        m.compile(optimizer="rmsprop",loss="binary_crossentropy")
        stats=m.train_on_batch(np.ones((3,5,7)),np.ones((3,1)))
        self.assertTrue(np.isfinite(stats["loss"]))
