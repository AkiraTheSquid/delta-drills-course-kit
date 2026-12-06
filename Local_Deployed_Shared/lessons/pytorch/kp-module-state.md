---
kc: cnn.module-state
title: Modules, parameters and buffers
new_syntax: ['syntax.class', 'torch.nn.Module', 'builtin.super', 'torch.nn.Parameter', 'Tensor.register_buffer']
concepts: [module, parameter, buffer]
supporting: ['python.defining-functions', 'python.dots-and-imports', 'torch.elementwise-ops', 'torch.tensor-model', 'tensor.row-normalization', 'torch.slice-assignment', 'torch.dtype-astype', 'python.control-flow']
previews: []
faded: [1169, 1170, 1172, 1171]
guided: []
independent: [1173, 1174, 1175, 1176, 1179, 1181, 1178, 1180, 1177]
integrated: [1182, 1183, 1184]
---

## Concept: A module is a callable computation

PyTorch packages a computation as a class that inherits from `t.nn.Module`. You write one method, `forward(self, x)`, that says how an input becomes an output.

The shape is always the same: `class Name(t.nn.Module):`, then `def forward(self, x):` indented inside it, then `return` the result. `self` is the instance the method was called on; every method receives it first.

```python
import torch as t
class Positive(t.nn.Module):
    def forward(self,x):
        return x.clamp(min=0)
m=Positive()
print(m(t.tensor([-3.,2.])))
# Hidden checks
assert m(t.tensor([-3.,2.])).tolist()==[0.,2.]
```

`Positive()` builds an instance; `m(x)` calls it. Call the instance, not `m.forward(x)`: the call goes through `Module.__call__`, which runs framework hooks around `forward`. Calling `forward` directly skips them, so it works until the day a hook matters.

```python
x=t.tensor([-1.,5.])
print(m(x), m.forward(x))
# Hidden checks
assert t.equal(m(x),m.forward(x))
```

Even a stateless step is worth making a module: a network is a tree of modules, and a tree whose leaves are all modules can be printed, moved and saved with one call. A module with no state has no parameters.

```python
print(list(m.parameters()))
# Hidden checks
assert list(m.parameters())==[]
```

## Worked example: Building a stateless module that clips into a range

The problem: build a module that clips every entry of any tensor into `[-1, 1]`, run it on a vector and on a matrix, and confirm it has no parameters.

The idea: a class with only `forward`; `clamp` with both bounds does the clipping. Map the givens: no state, so no `__init__`.

```python
import torch as t
class Clip(t.nn.Module):
    def forward(self,x):
        return x.clamp(min=-1,max=1)
m=Clip()
print(m(t.tensor([-3.,.5,2.])))
# Hidden checks
assert m(t.tensor([-3.,.5,2.])).tolist()==[-1.,.5,1.]
```

`forward` uses only elementwise operations, so any shape works.

```python
print(m(t.tensor([[4.,-.25],[0.,-9.]])))
# Hidden checks
assert m(t.tensor([[4.,-.25],[0.,-9.]])).tolist()==[[1.,-.25],[0.,-1.]]
```

Nothing is stored, so there is nothing to train.

```python
print(list(m.parameters()))
# Hidden checks
assert list(m.parameters())==[]
```

The module maps `[-3, 0.5, 2]` to `[-1, 0.5, 1]` and owns no parameters.

## Faded practice

### q1169
Return a parameter-free ReLU module. For any float tensor x, preserve positive entries and replace negative entries with zero.

```python starter
import torch as t

def solve():
    pass
```

```python solution
import torch as t

def solve():
    class ReLU(t.nn.Module):
        def forward(self,x):
            return x.clamp(min=0)
    return ReLU()
```

## Concept: Parameters are the state an optimizer learns

State that training should change is a `t.nn.Parameter`, assigned to an attribute of `self` inside `__init__`. Three fixed lines: `def __init__(self):`, then `super().__init__()` FIRST, then `self.weight = t.nn.Parameter(tensor)`. `forward` reads `self.weight` like any attribute.

```python
import torch as t
class Scale(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return x*self.weight
m=Scale(t.tensor(1.5))
print(m(t.tensor([2.,-4.])))
# Hidden checks
assert m(t.tensor([2.,-4.])).detach().tolist()==[3.,-6.]
```

`super().__init__()` runs `Module`'s own constructor, which creates the registry. The next line, attaching a `Parameter` to `self`, is caught by that registry and recorded, so `named_parameters()` can later hand it to an optimizer. `Parameter` also sets `requires_grad=True`.

```python
print([n for n,_ in m.named_parameters()])
print(m.weight.requires_grad)
# Hidden checks
assert [n for n,_ in m.named_parameters()]==["weight"]
```

`w.clone()` copies the starting value. Without it the parameter would share memory with `w`, and training would silently change the caller's tensor.

A parameter can be FROZEN: still registered, still saved, but given `requires_grad=False` so no gradient reaches it.

```python
f=t.nn.Parameter(t.tensor(2.),requires_grad=False)
print(f.requires_grad)
# Hidden checks
assert not f.requires_grad
```

Reading `self.weight` twice in `forward` uses ONE tensor twice. It is still one parameter, and gradients from both uses add into it.

A module can own other modules. Assign a child module to `self` in `__init__`, and the parent's `named_parameters()` finds the child's parameters, prefixed by the child's attribute name: `scale.weight`.

```python
class Parent(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale=Scale(t.tensor(2.))
    def forward(self,x):
        return self.scale(x)
print([n for n,_ in Parent().named_parameters()])
# Hidden checks
assert [n for n,_ in Parent().named_parameters()]==["scale.weight"]
```

`print(m)` shows a module's name and children. Defining `extra_repr(self)` to return a string adds that string inside the brackets.

## Worked example: Building modules with trainable weights and checking what training sees

The problem: build a module whose parameter `weight` starts at `[1, -2, 0.5]` and returns the weighted sum of `x` along its last axis; check its parameters. Then build a frozen variant, a module that reads one scalar weight on both sides of a ReLU, a parent that finds a child's weight, and a module that reports its weight when printed.

The idea: `Parameter` in `__init__` after `super().__init__()`; everything else is ordinary tensor code in `forward`. Map the givens: `w` is `(3,)`, so `x` is `(..., 3)` and the output is `(...)`.

```python
import torch as t
class WeightedSum(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return (x*self.weight).sum(dim=-1)
w=t.tensor([1.,-2.,.5])
m=WeightedSum(w)
x=t.tensor([[2.,1.,4.],[0.,1.,0.]])
print(m(x))
# Hidden checks
assert m(x).tolist()==[2.,-2.]
```

Row `0` is `2 - 2 + 2 = 2`. The optimizer would receive one tensor named `weight`, a copy of `w`.

```python
print([n for n,_ in m.named_parameters()])
print(m.weight.data_ptr()==w.data_ptr())
# Hidden checks
assert m.weight.data_ptr()!=w.data_ptr()
```

Frozen: the same module with `requires_grad=False`. It is still listed as a parameter, but a backward pass leaves its gradient empty.

```python
class Frozen(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone(),
                                   requires_grad=False)
    def forward(self,x):
        return x*self.weight
fz=Frozen(t.tensor(3.))
print([n for n,_ in fz.named_parameters()])
print(fz.weight.requires_grad)
# Hidden checks
assert not fz.weight.requires_grad
```

One scalar on both sides of a ReLU: `weight · relu(weight · x)`. With `weight = -2` and `x = [-1, 3]`, the inner products are `[2, -6]`, ReLU gives `[2, 0]`, and the outer product gives `[-4, 0]`.

```python
class Twice(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return (x*self.weight).clamp(min=0)*self.weight
tw=Twice(t.tensor(-2.))
print(tw(t.tensor([-1.,3.])))
print(len(list(tw.parameters())))
# Hidden checks
assert tw(t.tensor([-1.,3.])).tolist()==[-4.,0.]
```

The two uses share one parameter, and the gradient adds both paths. For `x = -1` the output is `w · (w · x) = w² · x`, whose derivative in `w` is `2 · w · x = 4`.

```python
tw(t.tensor([-1.])).sum().backward()
print(tw.weight.grad)
# Hidden checks
assert tw.weight.grad.item()==4.
```

A parent that owns a child named `scale`, and returns the positive part of `scale(x)`. Parameter discovery finds `scale.weight`.

```python
class Scale(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.weight=t.nn.Parameter(w.clone())
    def forward(self,x):
        return x*self.weight
class Model(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.scale=Scale(w)
    def forward(self,x):
        return self.scale(x).clamp(min=0)
pm=Model(t.tensor(2.))
print([n for n,_ in pm.named_parameters()])
print(pm(t.tensor([-1.,3.])))
# Hidden checks
assert [n for n,_ in pm.named_parameters()]==["scale.weight"]
```

Reporting the weight when printed: `extra_repr` returns a string, and `.item()` turns the one-element tensor into a plain number.

```python
class Shown(Scale):
    def extra_repr(self):
        return "weight="+str(self.weight.item())
print(Shown(t.tensor(.5)))
# Hidden checks
assert Shown(t.tensor(.5)).extra_repr()=="weight=0.5"
```

`WeightedSum` gives `[2, -2]` from one copied parameter; the shared-weight module gives `[-4, 0]` with gradient `4`; the parent sees `scale.weight`.

## Faded practice

### q1170
Implement learned scaling: output x multiplied by weight. w: scalar float tensor. Return a new module; register its learnable scalar as weight. Its forward accepts float tensors x of arbitrary shape.

```python starter
import torch as t

def solve(w):
    pass
```

```python solution
import torch as t

def solve(w):
    class Scale(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=t.nn.Parameter(w.clone())
        def forward(self,x):
            return x*self.weight
    return Scale()
```

### q1172
Return an affine scalar module with optional bias. w is a scalar float tensor; b is a scalar float tensor or None. Register weight; register bias only when supplied.

```python starter
import torch as t

def solve(w,b):
    pass
```

```python solution
import torch as t

def solve(w,b):
    class Affine(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=t.nn.Parameter(w.clone())
            self.bias=t.nn.Parameter(b.clone()) if b is not None else None
        def forward(self,x):
            y=x*self.weight
            return y if self.bias is None else y+self.bias
    return Affine()
```

## Concept: Buffers are state that is saved but not trained

Some state belongs to a model without being learned: a fixed scale, a mask, a call count, later BatchNorm's running statistics. Register it with `self.register_buffer("name", tensor)` in `__init__`, after `super().__init__()`, and read it as `self.name`.

```python
import torch as t
class Offset(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset",t.tensor(3.))
    def forward(self,x):
        return x+self.offset
m=Offset()
print(m(t.tensor([1.,-1.])))
# Hidden checks
assert m(t.tensor([1.,-1.])).tolist()==[4.,2.]
```

A buffer is NOT returned by `parameters()`, so the optimizer never touches it.

```python
print(list(m.parameters()))
# Hidden checks
assert list(m.parameters())==[]
```

But `Module` tracks it: `m.to(dtype)` converts it, and `state_dict()` saves it, so a reloaded model has the same value. A plain tensor attribute would be left behind by both.

```python
print(m.to(t.float64).offset.dtype)
print(list(m.state_dict()))
# Hidden checks
assert list(m.state_dict())==["offset"]
```

The rule for choosing: the optimizer should update it → `Parameter`; it must travel with the model but never be trained → buffer; neither → not model state.

A buffer can be changed inside `forward`, in place, for bookkeeping such as counting calls: `self.calls += 1`.

## Worked example: Giving a module a fixed scale and a call counter

The problem: build a module that multiplies by a FIXED scale taken from `w = 4`, and one that counts its forward calls in an integer buffer named `calls`, starting at `0`, and returns `x` unchanged. Check that neither has parameters, call the counter three times, and save its state.

The idea: `register_buffer` for both; the counter edits its buffer in `forward`. Map the givens: both buffers are scalars; `calls` is an integer tensor, `t.tensor(0)`.

```python
import torch as t
class FixedScale(t.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.register_buffer("scale",w.clone())
    def forward(self,x):
        return x*self.scale
fs=FixedScale(t.tensor(4.))
print(fs(t.tensor([1.,-.5])))
print(list(fs.parameters()), list(fs.state_dict()))
# Hidden checks
assert fs(t.tensor([1.,-.5])).tolist()==[4.,-2.]
assert list(fs.parameters())==[]
```

The counter: start at `0`, add `1` in place on every call, return the input as it came.

```python
class Counter(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls",t.tensor(0))
    def forward(self,x):
        self.calls+=1
        return x
c=Counter()
for _ in range(3):
    out=c(t.tensor([7.]))
print(c.calls, out)
# Hidden checks
assert c.calls.item()==3 and out.tolist()==[7.]
```

The count is saved with the model: a fresh counter loaded from this state dict starts at `3`.

```python
fresh=Counter()
fresh.load_state_dict(c.state_dict())
print(fresh.calls)
# Hidden checks
assert fresh.calls.item()==3
```

The fixed scale maps `[1, -0.5]` to `[4, -2]` with no parameters; the counter reads `3` after three calls and keeps it through a save and reload.

## Faded practice

### q1171
Return a calibrated module: subtract fixed scalar b, then multiply by learned scalar w. Store weight as a Parameter and offset as a buffer; both inputs are scalar float tensors.

```python starter
import torch as t

def solve(w,b):
    pass
```

```python solution
import torch as t

def solve(w,b):
    class Calibrated(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=t.nn.Parameter(w.clone())
            self.register_buffer("offset",b.clone())
        def forward(self,x):
            return (x-self.offset)*self.weight
    return Calibrated()
```

## Solo practice

### q1173
Return a parameter-free module whose forward clips any float tensor x into [0,1]: entries below zero become zero, entries above one become one.

### q1174
Return a module that multiplies x by a FIXED scalar taken from w: store it as a buffer named scale, so the module has no parameters.

### q1175
Return a module that adds a trainable scalar offset to x: register the scalar from w as a parameter named bias.

### q1176
Return a module that counts its forward calls in an integer buffer named calls (starting at zero) and returns x unchanged.

### q1179
Return a learned scaling module whose parameter weight (from w) is FROZEN: it stays a registered parameter but requires no gradient. Forward returns x times weight.

### q1181
Return a learned scaling module (parameter weight from w, forward x times weight) whose extra_repr reports the current weight as the string "weight=<value>", using the tensor's item().

### q1178
Return a module with a trainable vector parameter weight initialized from w (n,), whose forward returns the weighted sum of x (...,n) along its last axis, shape (...).

### q1180
Return a module using the same trainable scalar on both sides of a ReLU: the positive part of (x times weight), then multiplied by weight again. Register weight only once. w: scalar float tensor.

### q1177
Return a model containing one child module named scale, whose sole parameter weight starts at scalar tensor w. Output is the positive part of scale(x), that is, of (x times that weight). Parent parameter discovery must find scale.weight.

## Integrated practice

### q1182
Return a module computing weight × ReLU(weight × x), with one child named scale owning one trainable scalar weight initialized from w. Both occurrences share that parameter and accumulate gradients into it.

### q1183
Return a module with two child modules named first and second, each owning one trainable scalar parameter weight (from w and from b); forward returns second(first(x)), where each child multiplies by its weight. Gradients must reach both children.

### q1184
Return a learned scaling module (parameter weight from w) that also counts forward calls in a buffer named calls; forward returns x times weight. Its state dict must carry both, so a fresh instance loaded from it reports the same count.

## Misconceptions

- **Any tensor attribute is trainable.** Only a `t.nn.Parameter` is handed to the optimizer; a plain tensor on `self` is invisible to `parameters()`, `to()` and `state_dict()`.
- **`super().__init__()` is boilerplate that can go anywhere.** It creates the registries; a `Parameter` or buffer assigned before it has nowhere to go and raises.
- **Fixed state can be a plain attribute.** If it must move with the model or be saved, it is a buffer; otherwise it is lost on `to()` and on reload.
- **Using a parameter twice makes two copies.** Reading `self.weight` in two places shares one tensor, and both uses accumulate gradient into it; a second, independent value needs a second `Parameter`.
