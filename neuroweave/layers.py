"""Layer descriptions. Shapes are inferred when the plan is built."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Dense:
    units: int
    activation: object = None

@dataclass(frozen=True)
class Conv2D:
    filters: int
    kernel: int = 3
    stride: int = 1
    padding: int = 0
    activation: object = None

@dataclass(frozen=True)
class BatchNorm:
    pass

@dataclass(frozen=True)
class Flatten:
    pass

@dataclass(frozen=True)
class Activation:
    name: str

@dataclass(frozen=True)
class RNN:
    units: int
    return_sequences: bool = True

class GRU(RNN):
    pass

class LSTM(RNN):
    pass

@dataclass(frozen=True)
class Attention:
    heads: int = 1
    causal: bool = False


CNN = Conv2D
SimpleRNN = RNN
BatchNormalization = BatchNorm
MultiHeadAttention = Attention

def ReLU():
    return Activation("relu")

def Softmax():
    return Activation("softmax")
