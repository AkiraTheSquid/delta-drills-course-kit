---
kc: cnn.mlp
title: A two-layer MLP for images
new_syntax: []
concepts: [flatten-per-image, hidden-nonlinearity]
supporting: ['cnn.linear-layer', 'torch.reshape-flatten', 'tensor.classifier-evaluation']
previews: []
faded: [1201, 1202, 1203, 1204]
guided: []
independent: [1207, 1206, 1208, 1205, 1209, 1213, 1211, 1210, 1212]
integrated: [1214, 1215, 1216]
---

## Concept: Flatten each image, not the batch

An MLP reads one vector of features per example, but an image arrives as `(channels, height, width)`. So the first step turns each image into one vector, keeping examples apart.

`x.reshape(x.shape[0], -1)` keeps axis `0`, the batch, and merges everything after it into one feature axis. `-1` tells reshape to work out that length: `channels · height · width`, every value in one image.

```python
import torch as t
x=t.arange(12.).reshape(2,2,3)
flat=x.reshape(x.shape[0],-1)
print(flat)
# Hidden checks
assert flat.tolist()==[[0.,1.,2.,3.,4.,5.],[6.,7.,8.,9.,10.,11.]]
```

Keep axis `0`. `x.reshape(-1)` would glue the images into one long vector, and the layer's input width would depend on the batch size.

```python
print(x.reshape(-1).shape, flat.shape)
# Hidden checks
assert x.reshape(-1).shape==(12,) and flat.shape==(2,6)
```

The first layer is then an ordinary linear layer on `(batch, pixels)`: weight `(hidden, pixels)`, bias `(hidden,)`, output `(batch, hidden)`. Pixel order does not matter, since the layer learns one weight per position and the order is the same every time.

```python
w1=t.ones(4,6)
b1=t.zeros(4)
print((flat@w1.T+b1).shape)
# Hidden checks
assert (flat@w1.T+b1).shape==(2,4)
```

## Worked example: Flattening two-channel images into a first layer

The problem: two images, each with `2` channels of `1 × 2` pixels. Three hidden units: unit `0` adds pixel values `0` and `2`, unit `1` is value `1` minus value `3`, unit `2` is value `0` minus value `2`, with biases `[-1, 2, 1]`. Find the flattened batch and the hidden pre-activations.

The idea: flatten per image, then one affine map. Map the givens: `pixels = 2 · 1 · 2 = 4`, so `w1` is `(3, 4)`.

```python
import torch as t
x=t.tensor([[[[1.,0.]],[[2.,1.]]],
            [[[0.,1.]],[[0.,3.]]]])
flat=x.reshape(x.shape[0],-1)
print(x.shape, flat)
# Hidden checks
assert flat.tolist()==[[1.,0.,2.,1.],[0.,1.,0.,3.]]
```

Channel `0`'s pixels come first, then channel `1`'s: row-major order.

```python
w1=t.tensor([[1.,0.,1.,0.],[0.,1.,0.,-1.],
             [1.,0.,-1.,0.]])
b1=t.tensor([-1.,2.,1.])
pre=flat@w1.T+b1
print(pre)
# Hidden checks
assert pre.tolist()==[[2.,1.,0.],[-1.,0.,1.]]
```

Image `0`: unit `0` is `1 + 2 - 1 = 2`. Image `1`: unit `1` is `1 - 3 + 2 = 0`. The pre-activations are `(2, 3)`: one row per image, one column per hidden unit.

## Faded practice

### q1201
Return image features, shape (b,pixels). x: images (b,...), float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    return x.reshape(x.shape[0],-1)
```

### q1202
Return hidden pre-activation values, shape (b,hidden). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,). pixels is the number of values in one image.

```python starter
import torch as t

def solve(x,w1,b1):
    pass
```

```python solution
import torch as t

def solve(x,w1,b1):
    return x.reshape(x.shape[0],-1)@w1.T+b1
```

## Concept: A nonlinearity between the layers makes a new representation

Two linear layers in a row are one linear layer: `(x @ w1.T) @ w2.T = x @ (w2 @ w1).T`. Stacking adds parameters but no expressive power.

```python
import torch as t
x=t.tensor([[1.,2.]])
w1=t.tensor([[1.,1.],[-1.,1.]])
w2=t.tensor([[2.,1.]])
print((x@w1.T)@w2.T, x@(w2@w1).T)
# Hidden checks
assert t.equal((x@w1.T)@w2.T,x@(w2@w1).T)
```

An activation between them breaks this. ReLU, `clamp(min=0)`, zeroes every negative hidden value, so different inputs switch different hidden units on and off, and the second layer sees a different linear map in different regions of input space.

```python
x=t.tensor([[-1.,2.],[3.,-2.]])
h=(x@w1.T).clamp(min=0)
print(h)
# Hidden checks
assert h.tolist()==[[1.,3.],[1.,0.]]
```

The full forward: flatten, first affine, ReLU, second affine. The output layer has NO activation: its outputs are logits, raw class scores, and the loss turns them into probabilities itself.

Logits are read along the class axis, `dim=1`: `argmax` is the prediction; the stable softmax (shift by the row maximum, exponentiate, divide by the row total) gives probabilities.

```python
logits=t.tensor([[2.,0.],[1.,3.]])
z=logits-logits.max(dim=1,keepdim=True)[0]
print(logits.argmax(dim=1))
print(z.exp()/z.exp().sum(dim=1,keepdim=True))
# Hidden checks
assert logits.argmax(dim=1).tolist()==[0,1]
```

Hidden activations are read along the batch axis or per example: a unit at `0` for every example is dead; `(h > 0).sum(dim=1)` counts how many units each example switches on.

## Worked example: Running the full network and probing its hidden units

The problem: the images and first layer from the last example, then a head with `w2 = [[1, -1, 2], [0, 2, 1]]` and `b2 = [1, 0]`. Find the hidden activations, their mean over the batch, the active count per example, the logits, their batch mean, the predictions, the probabilities, the logits with hidden unit `0` silenced, hidden unit `0`'s contribution to each logit, the change from removing ReLU, and the logits relative to class `0`.

The idea: flatten, affine, ReLU, affine; every question is one edit or one reduction. Map the givens: `b = 2`, `pixels = 4`, `hidden = 3`, `classes = 2`.

```python
import torch as t
x=t.tensor([[[[1.,0.]],[[2.,1.]]],
            [[[0.,1.]],[[0.,3.]]]])
w1=t.tensor([[1.,0.,1.,0.],[0.,1.,0.,-1.],
             [1.,0.,-1.,0.]])
b1=t.tensor([-1.,2.,1.])
w2=t.tensor([[1.,-1.,2.],[0.,2.,1.]])
b2=t.tensor([1.,0.])
flat=x.reshape(x.shape[0],-1)
pre=flat@w1.T+b1
h=pre.clamp(min=0)
print(h)
# Hidden checks
assert h.tolist()==[[2.,1.,0.],[0.,0.,1.]]
```

ReLU zeroed image `1`'s `-1`. Mean per hidden unit over the batch, and the number of active (positive) units per image.

```python
print(h.mean(dim=0))
print((h>0).sum(dim=1))
# Hidden checks
assert h.mean(dim=0).tolist()==[1.,.5,.5]
assert (h>0).sum(dim=1).tolist()==[2,1]
```

Logits: image `0` is `2 - 1 + 0 + 1 = 2` and `0 + 2 + 0 + 0 = 2`.

```python
y=h@w2.T+b2
print(y)
# Hidden checks
assert y.tolist()==[[2.,2.],[3.,1.]]
```

Batch mean of the logits, `dim=0`; predictions, `argmax(dim=1)`. Image `0` ties, and ties choose the first class.

```python
print(y.mean(dim=0))
print(y.argmax(dim=1))
# Hidden checks
assert y.mean(dim=0).tolist()==[2.5,1.5]
assert y.argmax(dim=1).tolist()==[0,0]
```

Probabilities by the stable softmax along the class axis. The tie gives `0.5` each.

```python
z=y-y.max(dim=1,keepdim=True)[0]
p=z.exp()/z.exp().sum(dim=1,keepdim=True)
print(p)
# Hidden checks
assert t.allclose(p,t.softmax(y,dim=1))
```

Silencing hidden unit `0`: copy `h`, set column `0` to zero, run the head. Image `0` loses `2` from class `0` and now predicts class `1`.

```python
hs=h.clone()
hs[:,0]=0
print(hs@w2.T+b2)
# Hidden checks
assert (hs@w2.T+b2).tolist()==[[0.,2.],[3.,1.]]
```

Unit `0`'s contribution to every logit, bias excluded: its activation `(b, 1)` times its column of `w2` lined up as `(1, classes)`.

```python
print(h[:,0,None]*w2[None,:,0])
# Hidden checks
assert (h[:,0,None]*w2[None,:,0]).tolist()==[[2.,0.],[0.,0.]]
```

Removing the nonlinearity: run the head on `pre` instead of `h`, and subtract the normal logits. Only image `1`, whose `-1` ReLU had zeroed, changes.

```python
plain=pre@w2.T+b2
print(plain-y)
# Hidden checks
assert (plain-y).tolist()==[[0.,0.],[-1.,0.]]
```

Logits relative to each image's class-`0` score: subtract column `0`, kept as `(b, 1)`.

```python
print(y-y[:,0,None])
# Hidden checks
assert (y-y[:,0,None]).tolist()==[[0.,0.],[0.,-2.]]
```

The logits are `[[2, 2], [3, 1]]`: both images predict class `0`, image `0` by a tie. Silencing unit `0` flips image `0` to class `1`, and dropping ReLU changes only image `1`.

## Faded practice

### q1203
Return hidden activations after the positive-part nonlinearity, shape (b,hidden). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,). pixels is the number of values in one image.

```python starter
import torch as t

def solve(x,w1,b1):
    pass
```

```python solution
import torch as t

def solve(x,w1,b1):
    flat=x.reshape(x.shape[0],-1)
    h=(flat@w1.T+b1).clamp(min=0)
    return h
```

### q1204
Return classifier logits, shape (b,classes). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

```python starter
import torch as t

def solve(x,w1,b1,w2,b2):
    pass
```

```python solution
import torch as t

def solve(x,w1,b1,w2,b2):
    flat=x.reshape(x.shape[0],-1)
    h=(flat@w1.T+b1).clamp(min=0)
    y=h@w2.T+b2
    return y
```

## Solo practice

### q1207
Return mean hidden activation over the batch, shape (hidden,). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,). pixels is the number of values in one image.

### q1206
Return predicted class indices, shape (b,); ties choose first. x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1208
Return number of active hidden features per example, shape (b,); positive values are active. x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,). pixels is the number of values in one image.

### q1205
Return the logits of the two-layer image classifier averaged over the batch, shape (classes,). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1209
Return logits with the first hidden feature set to zero after ReLU, shape (b,classes). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1213
Return logits relative to each example’s first class score, shape (b,classes). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1211
Return the change in logits caused by removing the hidden nonlinearity, shape (b,classes): linear-only minus normal model. x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1210
Return class probabilities (softmax of the logits over classes), shape (b,classes). x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

### q1212
Return the first hidden feature’s contribution to every logit, shape (b,classes), excluding output bias. x: images (b,...), float; w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden). pixels is the number of values in one image.

## Integrated practice

### q1214
Build a learned two-layer image classifier from w1 (hidden,pixels), b1 (hidden,), w2 (classes,hidden), b2 (classes,). Return a module mapping images (b,...) to logits (b,classes), with ReLU only between layers. Register parameters as w1,b1,w2,b2.

### q1215
Return a learned image classifier with two affine layers and ReLU between them, initialized from w1 (hidden,pixels), b1 (hidden,), w2 (classes,hidden), b2 (classes,). Images have shape (batch,...); when pixels equals classes, logits also include the original image values in pixel order. Register w1,b1,w2,b2.

### q1216
Build the two-layer image classifier as a module with two child modules named first and second, each registering its own weight and bias (from w1,b1 and w2,b2); forward flattens images (b,...), applies first, ReLU, then second, returning logits (b,classes). w1: (hidden,pixels); b1: (hidden,); w2: (classes,hidden); b2: (classes,). pixels is the number of values in one image.

## Misconceptions

- **`x.reshape(-1)` flattens the images.** It flattens the whole batch into one vector; the batch axis must be kept.
- **Two linear layers learn more than one.** Without a nonlinearity between them they compose into a single linear map.
- **The output layer needs ReLU or softmax.** Logits are consumed raw by the loss; an activation there changes the model.
- **`pixels` is `height * width`.** It is every value in one image, channels included.
