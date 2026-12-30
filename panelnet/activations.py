"""Pass a descriptor to Dense/Conv2D or insert it as a standalone layer."""
from .layers import Activation

relu = Activation("relu")
leaky_relu = Activation("leaky_relu")
sigmoid = Activation("sigmoid")
tanh = Activation("tanh")
silu = Activation("silu")
swish = silu
gelu = Activation("gelu")
softmax = Activation("softmax")

def get(value):
    if isinstance(value,Activation):
        return value
    if value=="swish":
        return silu
    if value not in ("relu","leaky_relu","sigmoid","tanh","silu","gelu","softmax"):
        raise ValueError(f"unknown activation {value!r}")
    return Activation(value)
