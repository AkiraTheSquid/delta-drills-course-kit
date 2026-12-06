---
kc: cnn.linear-layer
title: The linear layer
new_syntax: []
concepts: [weight-rows, leading-axes]
supporting: ['cnn.module-state', 'torch.dot-matmul-patterns', 'torch.transpose-axes', 'torch.broadcasting-rules', 'torch.axis-reductions', 'torch.argmin-argmax', 'torch.reshape-flatten']
previews: []
faded: [1185, 1186, 1187, 1188]
guided: []
independent: [1200, 1197, 1191, 1192, 1195, 1193, 1190, 1194, 1189]
integrated: [1198, 1199, 1196]
---

## Concept: Each output owns a weight row

A linear layer turns `in_features` numbers into `out_features` numbers. It stores one weight ROW per output, so the weight is `(out_features, in_features)`, plus one bias per output, `(out_features,)`.

Output `j` is row `j` of the weight dotted with the input, plus `b[j]`. For one input vector that is `w @ x + b`.

```python
import torch as t
x=t.tensor([1.,2.])
w=t.tensor([[2.,0.],[0.,3.],[1.,-1.]])
b=t.tensor([1.,-1.,0.])
print(w[0]@x+b[0])
print(w@x+b)
# Hidden checks
assert (w@x+b).tolist()==[3.,5.,-1.]
```

For a batch, examples are ROWS of `x`, `(batch, in)`. Then the layer is `x @ w.T + b`: `w.T` is `(in, out)`, the inner `in` axes meet, and the result is `(batch, out)`.

```python
xb=t.tensor([[1.,2.],[0.,1.]])
print(xb@w.T)
# Hidden checks
assert (xb@w.T).tolist()==[[2.,6.,-1.],[0.,3.,-1.]]
```

The bias `(out,)` lines up with the LAST axis of `(batch, out)`, so broadcasting adds the same offset to every example's output `j`.

```python
print(xb@w.T+b)
# Hidden checks
assert (xb@w.T+b).tolist()==[[3.,5.,-1.],[1.,2.,-1.]]
```

Test with a non-square weight. Here `(2, 2) @ (3, 2)` has no shared inner axis, so a forgotten transpose fails loudly; with a square weight it would run and give wrong numbers.

```python
try:
    xb@w
except RuntimeError as e:
    print("shape mismatch:", type(e).__name__)
# Hidden checks
assert (xb@w.T).shape==(2,3)
```

## Worked example: Computing a layer's outputs and reading them per example

The problem: weight `w = [[1, 0, -1], [2, 1, 0]]`, bias `b = [4, -2]`, inputs `[3, 1, 2]` and `[2, 3, 3]`. Find the outputs; each example's best output; the outputs centred within each example; each example's total squared output; the output on `x` minus the output on a zero input; the output after first centring each input; and the tied-weight reconstruction `relu(x @ w.T + b) @ w`.

The idea: one product `x @ w.T + b`, then one reduction or edit per question along the last axis. Map the givens: `in = 3`, `out = 2`, batch `2`.

Outputs: example `0` is `3 - 2 + 4 = 5` and `6 + 1 - 2 = 5`; example `1` is `3` and `5`.

```python
import torch as t
x=t.tensor([[3.,1.,2.],[2.,3.,3.]])
w=t.tensor([[1.,0.,-1.],[2.,1.,0.]])
b=t.tensor([4.,-2.])
y=x@w.T+b
print(y)
# Hidden checks
assert y.tolist()==[[5.,5.],[3.,5.]]
```

Best output per example: `argmax` over the last axis. Example `0` ties, and ties choose the first.

```python
print(y.argmax(dim=-1))
# Hidden checks
assert y.argmax(dim=-1).tolist()==[0,1]
```

Centred within each example: subtract the example's mean output, kept as `(batch, 1)`.

```python
print(y-y.mean(dim=-1,keepdim=True))
# Hidden checks
assert (y-y.mean(dim=-1,keepdim=True)).tolist()==[[0.,0.],[-1.,1.]]
```

Total squared output per example: square, sum the last axis.

```python
print((y*y).sum(dim=-1))
# Hidden checks
assert (y*y).sum(dim=-1).tolist()==[50.,34.]
```

Output on `x` minus output on zero: the zero input gives just `b`, so the bias cancels and what remains is `x @ w.T`.

```python
z=t.zeros(3)@w.T+b
print(z)
print(y-z)
# Hidden checks
assert (y-z).tolist()==[[1.,7.],[-1.,7.]]
```

Centring the INPUT first is a different edit: subtract each example's mean over its `3` inputs, then apply the layer.

```python
xc=x-x.mean(dim=-1,keepdim=True)
print(xc@w.T+b)
# Hidden checks
assert t.allclose(xc@w.T+b,t.tensor([[5.,-1.],[3.,-3.]]))
```

Tied weights: encode with the layer and ReLU, then decode with the SAME `w`, untransposed: `(batch, out) @ (out, in)` gives back `(batch, in)`.

```python
h=(x@w.T+b).clamp(min=0)
print(h@w)
# Hidden checks
assert (h@w).tolist()==[[15.,5.,-5.],[13.,5.,-3.]]
```

The outputs are `[[5, 5], [3, 5]]`: best outputs `0` and `1`, total squares `50` and `34`, and the tied reconstruction is `(2, 3)` like the input.

## Faded practice

### q1185
Return the affine output, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

```python starter
import torch as t

def solve(x,w,b):
    pass
```

```python solution
import torch as t

def solve(x,w,b):
    y=x@w.T+b
    return y
```

### q1186
Return the affine output with zero bias, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features).

```python starter
import torch as t

def solve(x,w):
    pass
```

```python solution
import torch as t

def solve(x,w):
    return x@w.T
```

## Concept: Leading axes survive; only the last axis is transformed

The layer treats the LAST axis as features and every axis before it as "which example". A `(batch, seq, in)` input, a batch of token sequences, goes through the same `x @ w.T + b` and comes out `(batch, seq, out)`.

```python
import torch as t
x=t.ones(2,3,4)
w=t.ones(5,4)
print((x@w.T).shape)
# Hidden checks
assert (x@w.T).shape==(2,3,5)
```

It is the same weights at every example and every position: one shared map, not a weight per example. That is why every position is evidence for the same parameters.

To treat all positions as one flat list of examples, merge the leading axes: `reshape(-1, out)` keeps the feature axis and lets `-1` count the rest. A mean over that list's axis `0` is the mean over every example and position.

```python
y=t.arange(6.).reshape(1,3,2)
print(y.reshape(-1,2))
print(y.reshape(-1,2).mean(dim=0))
# Hidden checks
assert y.reshape(-1,2).mean(dim=0).tolist()==[2.,3.]
```

The weight is the layer's STATE, created once and reused on every call. A module registers it as a `t.nn.Parameter`; with no bias, it stores no bias at all, rather than a zero one.

```python
class NoBias(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return x@self.weight.T
m=NoBias(t.ones(5,4))
print([n for n,_ in m.named_parameters()])
# Hidden checks
assert [n for n,_ in m.named_parameters()]==["weight"]
```

## Worked example: Running one layer over a batch of sequences

The problem: the layer from the last example, `w = [[1, 0, -1], [2, 1, 0]]`, `b = [4, -2]`, on a batch of `2` sequences of `2` positions each. Find the output shape and values, the outputs as one list of examples, their mean over every example and position, one position on its own, and the same map as a module with no bias.

The idea: the product only touches the last axis. Map the givens: `x` is `(2, 2, 3)`, so the output is `(2, 2, 2)` and there are `4` examples in all.

```python
import torch as t
x=t.tensor([[[1.,0.,1.],[0.,1.,0.]],
            [[2.,2.,2.],[1.,0.,0.]]])
w=t.tensor([[1.,0.,-1.],[2.,1.,0.]])
b=t.tensor([4.,-2.])
y=x@w.T+b
print(y.shape)
print(y)
# Hidden checks
assert y.tolist()==[[[4.,0.],[4.,-1.]],[[4.,4.],[5.,0.]]]
```

All leading axes merged: `(4, 2)`, one row per example-position.

```python
flat=y.reshape(-1,w.shape[0])
print(flat)
# Hidden checks
assert flat.shape==(4,2)
```

Mean over every example and position: `(4 + 4 + 4 + 5) / 4` and `(0 - 1 + 4 + 0) / 4`.

```python
print(flat.mean(dim=0))
# Hidden checks
assert flat.mean(dim=0).tolist()==[4.25,.75]
```

One position on its own is a `(3,)` vector; the product gives `(2,)`, the matching row of the batched answer.

```python
print(x[1,0]@w.T+b)
# Hidden checks
assert t.equal(x[1,0]@w.T+b,y[1,0])
```

Per-example edits work at every position because they act on the last axis only. Outputs centred within each position: subtract the mean over `dim=-1`, kept with `keepdim=True`.

```python
print(y-y.mean(dim=-1,keepdim=True))
# Hidden checks
assert (y-y.mean(dim=-1,keepdim=True))[0,0].tolist()==[2.,-2.]
```

Inputs centred first, then the layer. Row `0` of `w`, `[1, 0, -1]`, sums to `0`, so subtracting a constant from the input leaves output `0` unchanged; row `1` sums to `3`, so output `1` drops by `3` times the input's mean. At position `[1, 1]` the input `[1, 0, 0]` has mean `1/3`: output `1` goes from `0` to `-1`.

```python
xc=x-x.mean(dim=-1,keepdim=True)
print(xc@w.T+b)
# Hidden checks
assert t.allclose((xc@w.T+b)[1,1],t.tensor([5.,-1.]))
```

As a module with no bias: the weight is its only parameter, and its output is `x @ w.T`, the batched answer minus `b`.

```python
class NoBias(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return x@self.weight.T
m=NoBias(w)
print(m(x)[0,0])
# Hidden checks
assert t.allclose(m(x),y-b)
```

The output is `(2, 2, 2)`; as `4` examples it averages `[4.25, 0.75]`.

## Faded practice

### q1187
Return positive parts of affine outputs, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

```python starter
import torch as t

def solve(x,w,b):
    pass
```

```python solution
import torch as t

def solve(x,w,b):
    y=x@w.T+b
    return y.clamp(min=0)
```

### q1188
Return the affine output averaged across output features, shape (...). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

```python starter
import torch as t

def solve(x,w,b):
    pass
```

```python solution
import torch as t

def solve(x,w,b):
    y=x@w.T+b
    return y.mean(dim=-1)
```

## Solo practice

### q1200
Return a learned affine module without bias: register weight from w (out,in) as its only parameter; forward maps (...,in) to (...,out).

### q1197
Return the affine output on x minus the affine output on an all-zero input, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1191
Return index of the largest affine output for every example, shape (...); ties choose first. x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1192
Return the affine output with all leading example axes combined, shape (number_of_examples,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1195
Return total squared affine activation per example, shape (...). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1193
Return the mean affine output across all examples and positions, shape (out_features,). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1190
Return the affine outputs centred to zero mean within each example, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1194
Return the tied-weight autoencoder output: encode with the affine map followed by ReLU, then decode by multiplying by w itself (no transpose, no decoder bias), shape (...,in_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

### q1189
Return the affine output of x after centring each example: subtract every example's own mean over in_features first, shape (...,out_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

## Integrated practice

### q1198
Return a new learned affine module initialized from float weight w (out,in) and bias b (out,). Its forward accepts (...,in) and returns (...,out); register parameters as weight and bias.

### q1199
Return an affine-then-ReLU module using supplied float weight w (out,in), bias b (out,). Register weight and bias; preserve every leading input axis.

### q1196
Return the residual tied-weight autoencoder output: reconstruction plus original input, shape (...,in_features). x: float (...,in_features); w: float (out_features,in_features); b: float (out_features,).

## Misconceptions

- **The weight is `(in, out)` so that `x @ w` works.** PyTorch stores `(out, in)`; the transpose belongs in the forward.
- **The bias has one entry per example.** It has one per output feature and broadcasts over every leading axis.
- **A batch needs a loop over examples.** One matrix product handles every example and every leading position with the same weights.
- **`bias=False` means a bias of zeros.** It means no bias tensor exists; the state is absent, not constant.
