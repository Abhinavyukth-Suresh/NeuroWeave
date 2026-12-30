# NeuroWeave

Define a sequential FP32 CPU network in Python, train on NumPy arrays and run a compiled C operation tape through ctypes. The compiler times weight layouts for each projection on the host CPU. C handles the forward pass, gradients and parameter updates. Python handles graph construction, mini-batches, losses and metrics.

## Run

Use 64-bit Python 3.10+ and a recent GCC or Clang. Run the commands from the project root. Windows users can try the included baseline x64 DLL in the release ZIP immediately. Rebuild locally for the measured native optimizations. Git clones require a build.

```sh
python -m pip install -r requirements.txt
python build.py --target native
python classify.py
python train.py
```

On Windows, use MinGW-w64. If competing compilers are installed, set the compiler directory first in PowerShell.

```powershell
$env:Path = "C:\msys64\mingw64\bin;$env:Path"
python build.py --cc gcc --target native
```

The build produces build/neuroweave.dll on Windows, build/neuroweave.so on Linux and build/neuroweave.dylib on macOS. Restart Python before rebuilding or switching targets. Native binaries use this CPU's features. Rebuild after moving to another CPU. Available targets include native, portable, avx2, avx512 and neon (ARM64). Explicit ISA targets require matching hardware. No runtime ISA dispatch is performed. The portable build uses the compiler baseline and four FP32 lanes. Windows x64 was tested. Other platforms are unverified.

To use from another project, put the directory containing both neuroweave/ and build/ on PYTHONPATH. NumPy is the sole Python runtime dependency. threadpoolctl is used for benchmarks. PyTorch is optional for reference tests and comparisons.

## Train a classifier

```python
import numpy as np
import neuroweave as nw
from neuroweave import layers, activations, optimizers, losses

rng = np.random.default_rng(42)
x = rng.normal(size=(513, 24)).astype("float32")
labels = np.argmax(x[:, :4], axis=1)

network = nw.models.Sequential([
    layers.Dense(64, activation=activations.relu),
    layers.BatchNormalization(),
    layers.Dense(4)
])
network.compile(
    optimizer=optimizers.Adam(learning_rate=0.003),
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"]
)
history = network.fit(x, labels, epochs=10, batch_size=32)
scores = network.predict(x[:10])
print(scores.argmax(-1), history.history["loss"])
network.save_weights("build/classifier4.npz")
```

For a fresh model, compile the same architecture with an explicit input_shape including batch size before load_weights. The NPZ includes weights and running batch statistics. Loading resets optimizer state. It does not restore training momentum, architecture or tuner decisions. Recompiling creates a new set of initialized parameters. Use one optimizer instance per model.

## Manual training

```python
from neuroweave import Sequential, Dense, optimizers

model = Sequential(Dense(16, activation="tanh"), Dense(4))
plan = model.compile((32, 24), optimizer=optimizers.AdamW(0.001))
xb = x[:32]
target = xb[:, :4]
out = plan(xb, training=True)
plan.backward(2 * (out - target) / out.size)
plan.apply_gradients()
print(plan.report)
```

Calling backward consumes one training forward. It returns the input gradient and fills plan.grads. Use plan.apply_gradients() for the compiled optimizer or plan.step(lr=0.01) for an explicit SGD step. To implement a custom optimizer, update each plan.params[key] in place using plan.grads[key], then call plan.sync() once. Never resize, replace or change the dtype of bound arrays. Their addresses are stored in C. The direct call requires the full compiled shape. fit, predict and evaluate also support a smaller final batch through a second plan. They copy current weights and batch statistics between plans. Copying can matter for tiny batches.

## Layer and optimizer reference

| Module | API and layout |
|---|---|
| layers.Dense(units, activation=None) | Projects the last dimension, preserving all leading dimensions. |
| layers.Conv2D(filters, kernel=3, stride=1, padding=0) | NHWC, square kernel, integer symmetric zero padding. CNN is an alias. The flattened kernel order is height, width, input channel, output channel. |
| layers.BatchNorm() | Normalize the last axis. Training uses batch statistics. Inference uses moving statistics with update weight 0.1 and epsilon 1e-5. BatchNormalization is an alias. |
| layers.Flatten() | Keep the batch axis and combine the rest. |
| layers.RNN, GRU, LSTM | Input (batch, time, features). Pass units and optionally return_sequences=False. Zero initial states, unidirectional, reset-after GRU. |
| layers.Attention(heads=1, causal=False) | Projected multi-head self-attention. Input (batch, time, embedding). Head count must divide embedding. MultiHeadAttention is an alias. |
| activations | relu, leaky_relu, tanh, sigmoid, gelu, silu, swish and softmax. Pass descriptors or strings to Dense/Conv2D, or use layers.Activation("gelu"). |
| optimizers | SGD with optional momentum and Nesterov, Adam, AdamW, Adagrad and RMSprop. All accept learning_rate. |
| losses | MeanSquaredError, MeanAbsoluteError, BinaryCrossentropy, CategoricalCrossentropy, SparseCategoricalCrossentropy. Cross-entropies accept from_logits. |
| models | Sequential, CompiledModel, History. Methods include add, compile, fit, train_on_batch, evaluate, predict, save_weights and load_weights. |

For classification use logits with from_logits=True for numerical stability. For probability inputs use sigmoid or softmax and from_logits=False. Sparse labels are integer class indices. Dense targets have the prediction shape. Custom losses accept (target, prediction) and return (scalar_loss, output_gradient). The optional accuracy metric covers binary and single-label classification.

```python
cnn = nw.Sequential([
    layers.Conv2D(16, 3, padding=1), layers.BatchNorm(),
    activations.relu, layers.Flatten(), layers.Dense(10)
]).compile((8, 28, 28, 1))

sequence = nw.Sequential([
    layers.GRU(64), layers.Attention(heads=4, causal=True),
    layers.LSTM(32, return_sequences=False), layers.Dense(2)
]).compile((8, 24, 12), optimizer="adam")
```

## What the compiler does

1. Infer tensor shapes, bind FP32 arrays, allocate gradient buffers, lower each operation into a native record and fuse compatible linear plus ReLU operations.
2. Time plain row-major, tiled row-major and two prepacked kernels. Auto selection uses per-projection medians on synthetic data, with a numerical check. Force a mode with layout="plain", "tiled", "packed4" or "packed8". Results in report include timing estimates, repeated uses and packed bytes.
3. Pack W[K,N] once as [ceil(N/P), K, P], with P twice the vector width. On AVX-512, P is 32 floats. Each depth step reads two contiguous vectors and reuses them across up to four or eight rows. Zero-pad final columns and copy back only valid results. Activations stay row-major between projections. There is no intermediate activation packing in a dense chain.
4. For objective="training", add a measured refresh cost amortized over shared uses. Supplying an optimizer defaults to this objective. SGD or another optimizer refreshes the packed weights after each update. For inference the refresh cost is excluded. The fastest isolated kernel can differ from the fastest whole-model configuration.
5. Run the C tape once per forward or backward call. RNNs project the whole input sequence at once and share the hidden weights across steps. Conv2D lowers patches once per forward and avoids that buffer for pointwise stride-one unpadded convolution. Attention computes stable row softmax. Backward uses a strided view of X for dW and small transposed weight panels for dX. Optimizer updates use one native call per parameter.

The vectorized gates use a range-reduced polynomial exponential for finite FP32 inputs, clamping negligible negative arguments below -80. This introduces small numerical differences. All correctness tests use tolerances.

## Testing and scope

```sh
python -m unittest discover -s tests -p test_numpy.py
python -m unittest discover -s tests -p test_framework.py
python benchmark.py
# Optional with CPU PyTorch installed
python -m unittest discover -s tests -v
python benchmark_torch.py
```

See BENCHMARKS.md, results.json and torch-results.json. This is a single-thread CPU implementation of the supplied sequential layers. It does not import existing Keras or PyTorch graphs. A plan owns mutable workspace and is unsuitable for simultaneous calls. It keeps intermediate activations and gradient buffers even for inference. Attention stores O(batch × heads × time²) probabilities, convolution may allocate a full patch matrix, and long recurrent sequences create many tape records. Use manageable batch and sequence sizes. Inputs require positive dimensions. Hardware and shape determine speed.

The extracted folder is a Git repository on main, with no remote configured. If your extractor omits the hidden .git directory, the archive also includes NeuroWeave.bundle. Recover Git history with `git clone NeuroWeave.bundle my-neuroweave` and rebuild inside the clone.


## Development & Tooling

The core logic, system architecture, and algorithmic design were created by the author. AI coding assistants were used to accelerate refactoring and benchmarking, and to guide performance optimizations from the benchmark analysis. All implementations were reviewed and verified by the author.
