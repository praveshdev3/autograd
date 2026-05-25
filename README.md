
# autograd

A tiny Autograd engine. Implements backpropagation (reverse-mode autodiff) over a dynamically built DAG and a small neural networks library on top of it with a PyTorch-like API. Both are tiny, with about 100 and 50 lines of code respectively. The DAG only operates over scalar values, so e.g. we chop up each neuron into all of its individual tiny adds and multiplies. However, this is enough to build up entire deep neural nets doing binary classification, as the demo notebook shows. Potentially useful for educational purposes.

### Installation

```bash
pip install autograd
```

### Example usage

Below is a slightly contrived example showing a number of possible supported operations:

```python
from autograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f
print(f'{g.data:.4f}') # prints 24.7041, the outcome of this forward pass
g.backward()
print(f'{a.grad:.4f}') # prints 138.8338, i.e. the numerical value of dg/da
print(f'{b.grad:.4f}') # prints 645.5773, i.e. the numerical value of dg/db
```

### Tracing / visualization

For added convenience, the notebook `trace_graph.ipynb` produces graphviz visualizations. E.g. this one below is of a simple 2D neuron, arrived at by calling `draw_dot` on the code below, and it shows both the data (left number in each node) and the gradient (right number in each node).

```python
from autograd import nn
n = nn.Neuron(2)
x = [Value(1.0), Value(-2.0)]
y = n(x)
dot = draw_dot(y)
```

![2d neuron](gout.svg)

### Running tests

To run the unit tests you will have to install [PyTorch](https://pytorch.org/), which the tests use as a reference for verifying the correctness of the calculated gradients. Then simply:

```bash
python -m pytest
```

### Big Picture

This project is a minimal deep learning framework built from scratch to demonstrate how **automatic differentiation** and **neural networks** work internally.

#### Flow

```text
Input Numbers
      ↓
Value Objects (track math + gradients)
      ↓
Neurons
      ↓
Layers
      ↓
MLP (full neural network)
      ↓
Prediction
      ↓
Backward Pass (learning)
```

#### `Value` Class

The `Value` class stores:
- Numerical data
- Gradients
- Operation history

Example:

```python
x = Value(2.0)
y = x * x + 3
y.backward()
```

It automatically builds a computational graph and computes gradients using backpropagation.

#### ReLU Activation

ReLU introduces non-linearity, helping neural networks learn complex patterns.

#### Neuron

A neuron computes:

#### Neural Network Structure

- **Neuron** → basic computation unit
- **Layer** → group of neurons
- **MLP** → stack of layers forming a neural network


```text
Input Numbers
      ↓
Value Objects (track math + gradients)
      ↓
Neurons
      ↓
Layers
      ↓
MLP (full neural network)
      ↓
Prediction
      ↓
Backward Pass (learning)
```

#### Summary

This project demonstrates:
- Computational graphs
- Automatic differentiation
- Backpropagation
- Neural networks from scratch

It provides a simple introduction to concepts used in frameworks like PyTorch.

# Credits

Special thanks to [Andrej Karpathy](https://github.com/karpathy) (@karpathy) for educational resources and inspiration.

### License

MIT