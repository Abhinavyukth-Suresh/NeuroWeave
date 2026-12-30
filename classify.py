"""Train a small classifier using only NumPy and NeuroWeave."""
import numpy as np
import neuroweave as nw
from neuroweave import layers, activations, optimizers, losses

rng=np.random.default_rng(41)
x=rng.standard_normal((635,16),dtype=np.float32)
y=(x@rng.standard_normal((16,3))).argmax(axis=1)

model=nw.models.Sequential([
    layers.Dense(48, activation=activations.relu),
    layers.Dense(3)
])
model.compile(optimizer=optimizers.Adam(learning_rate=0.01),
              loss=losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])
history=model.fit(x[:507],y[:507],epochs=10,batch_size=32,
                  validation_data=(x[507:],y[507:]))
print(model.evaluate(x[507:],y[507:]))
print("Predicted classes",model.predict(x[:5]).argmax(axis=-1))
#model.save_weights("build/classifier.npz")
