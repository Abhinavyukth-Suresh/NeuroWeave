"""NeuroWeave: fixed-shape CPU execution with a NumPy training interface."""
from . import layers, activations, optimizers, losses, models
from .models import Sequential, CompiledModel, History
from .layers import (Dense, Conv2D, CNN, BatchNorm, BatchNormalization,
                     Flatten, Activation, RNN, SimpleRNN, GRU, LSTM,
                     Attention, MultiHeadAttention)
from ._engine import WIDTH

activation = activations
