---
kc: cnn.batch-normalization
title: Batch normalization
new_syntax: ['syntax.with', 'torch.no_grad', 'Tensor.training']
concepts: [channel-statistics, running-statistics, train-eval]
supporting: ['cnn.module-state', 'torch.axis-reductions', 'torch.elementwise-ops', 'python.control-flow', 'torch.stack-concat-interleave']
previews: []
faded: [1297, 1298, 1299, 1300]
guided: []
independent: [1307, 460, 1303, 1304, 1306, 1308, 1301, 1302, 459, 1305, 1309]
integrated: [1310, 1311, 1312]
---

## Concept: One distribution per channel

A channel is one feature detector, so its output at every position of every image is a sample from ONE distribution. BatchNorm rescales each channel's distribution to mean `0` and variance `1`, then lets the network pick a new mean and spread through a learned shift `b` and scale `g`.

For `x` of shape `(batch, channels, height, width)`, channel statistics are taken over every axis EXCEPT the channel axis: `dim=(0, 2, 3)`. The result has one number per channel, `(channels,)`.

```python
import torch as t
x=t.tensor([[[[1.,3.]],[[2.,6.]]]])
mean=x.mean(dim=(0,2,3))
print(x.shape, mean)
# Hidden checks
assert mean.tolist()==[2.,4.]
```

A `(channels,)` vector cannot be subtracted from `x` as it is: broadcasting lines up TRAILING axes, so a length-`2` vector meets the width axis, not the channel axis. Reshape it to `(1, C, 1, 1)`, either with `reshape(1, C, 1, 1)` or by indexing `[None, :, None, None]`.

```python
m4=mean[None,:,None,None]
print(m4.shape, mean.reshape(1,2,1,1).shape)
print(x-m4)
# Hidden checks
assert (x-m4).tolist()==[[[[-1.,1.]],[[-2.,2.]]]]
```

The variance is the POPULATION variance: the plain mean of squared deviations from the channel mean, no `n - 1`. `x.var()` divides by `n - 1` by default and gives a different number.

```python
var=((x-m4)**2).mean(dim=(0,2,3))
print(var)
print(x[0,1].var())
# Hidden checks
assert var.tolist()==[1.,4.]
assert x[0,1].var().item()==8.
```

Normalize: subtract the mean, divide by `sqrt(var + eps)`. `eps` sits inside the root so a constant channel, variance `0`, divides by `sqrt(eps)` and comes out as zeros instead of `nan`.

```python
eps=1e-5
z=(x-m4)/t.sqrt(var[None,:,None,None]+eps)
print(z)
# Hidden checks
assert t.allclose(z,t.tensor([[[[-1.,1.]],[[-1.,1.]]]]),atol=1e-3)
```

The affine step: multiply by `g` and add `b`, both per channel and both lined up with axis `1`. After it, each channel has mean `b` and variance `g²` (just under, because of `eps`).

```python
g=t.tensor([3.,1.])
b=t.tensor([0.,5.])
y=z*g[None,:,None,None]+b[None,:,None,None]
print(y)
# Hidden checks
assert t.allclose(y,t.tensor([[[[-3.,3.]],[[4.,6.]]]]),atol=1e-3)
```

## Worked example: Normalizing a two-channel batch and checking its new statistics

The problem: two images, two channels, `1 × 2` pixels each. Channel `0` holds `5, 7` and `1, 3`; channel `1` holds `0, 4` and `4, 0`. With `g = [2, 1]`, `b = [1, -1]` and `eps = 1e-5`, find each channel's mean and population variance, the normalized and affine output, that output after ReLU, and the output's own per-channel mean and variance.

The idea: reduce over `(0, 2, 3)`, line each vector up with axis `1`, normalize, scale, shift. Map the givens: `x` is `(2, 2, 1, 2)`, so each channel pools `4` values.

Channel means: `(5 + 7 + 1 + 3) / 4 = 4` and `(0 + 4 + 4 + 0) / 4 = 2`.

```python
import torch as t
x=t.tensor([[[[5.,7.]],[[0.,4.]]],
            [[[1.,3.]],[[4.,0.]]]])
mean=x.mean(dim=(0,2,3))
m4=mean.reshape(1,2,1,1)
print(mean)
# Hidden checks
assert mean.tolist()==[4.,2.]
```

Population variances: channel `0`'s squared deviations are `1, 9, 9, 1`, mean `5`; channel `1`'s are all `4`, mean `4`.

```python
var=((x-m4)**2).mean(dim=(0,2,3))
v4=var.reshape(1,2,1,1)
print(var)
# Hidden checks
assert var.tolist()==[5.,4.]
```

Normalize. Channel `1` becomes `±1`; channel `0` becomes `±1/√5` and `±3/√5`.

```python
eps=1e-5
z=(x-m4)/t.sqrt(v4+eps)
print(z)
# Hidden checks
assert t.allclose(z[:,1].flatten(),t.tensor([-1.,1.,1.,-1.]),atol=1e-3)
```

Scale and shift, each reshaped to `(1, 2, 1, 1)`.

```python
g=t.tensor([2.,1.])
b=t.tensor([1.,-1.])
y=z*g.reshape(1,2,1,1)+b.reshape(1,2,1,1)
print(y)
# Hidden checks
assert t.allclose(y[0,0,0],t.tensor([1.894,3.683]),atol=1e-3)
```

ReLU after the affine step clips the negatives to `0`; channel `1`, shifted down by `1`, is all zeros.

```python
print(y.clamp(min=0))
# Hidden checks
assert y.clamp(min=0)[:,1].abs().max()<1e-5
```

The output's own statistics, by the same two reductions, stacked as `(2, channels)`, means first: means `b = [1, -1]`, variances just under `g² = [4, 1]`.

```python
ym=y.mean(dim=(0,2,3))
yv=((y-ym.reshape(1,2,1,1))**2).mean(dim=(0,2,3))
print(t.stack((ym,yv)))
# Hidden checks
assert t.allclose(t.stack((ym,yv)),t.tensor([[1.,-1.],[4.,1.]]),atol=1e-4)
```

Means `[4, 2]`, variances `[5, 4]`; after BatchNorm each channel has mean `b` and variance `g²`, whatever it started with.

## Faded practice

### q1297
Return per-channel batch means, shape (channels,). x: float (batch,channels,height,width).

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    mean=x.mean(dim=(0,2,3))
    return mean
```

### q1298
Return training-mode normalized and affine-transformed x. x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); eps > 0. Variance is the population variance.

```python starter
import torch as t

def solve(x,g,b,eps):
    pass
```

```python solution
import torch as t

def solve(x,g,b,eps):
    mean=x.mean(dim=(0,2,3))
    var=((x-mean[None,:,None,None])**2).mean(dim=(0,2,3))
    z=(x-mean[None,:,None,None])/t.sqrt(var[None,:,None,None]+eps)
    y=z*g[None,:,None,None]+b[None,:,None,None]
    return y
```

## Concept: Running statistics remember past batches

At evaluation time there may be no batch to take statistics from, only a single image. So during training BatchNorm keeps a RUNNING mean and variance per channel and updates them after every batch.

The update is an exponential moving average: `running = (1 - momentum) * running + momentum * batch_stat`. With `momentum = 0.25` each batch moves the estimate a quarter of the way toward itself; with `momentum = 1` the estimate is just the last batch.

```python
import torch as t
running=t.tensor([2.,6.])
batch_mean=t.tensor([4.,2.])
momentum=.25
print((1-momentum)*running+momentum*batch_mean)
# Hidden checks
assert ((1-momentum)*running+momentum*batch_mean).tolist()==[2.5,5.]
```

The running VARIANCE uses the same formula with the batch's variance as `batch_stat`. Here, as in ARENA's specification, that is the population variance. (PyTorch's built-in `BatchNorm2d` stores the `n - 1` variance in its buffer instead, so its running variance comes out slightly larger.)

A second update starts from the result of the first. Each one closes the same fraction of the remaining gap, so the estimate approaches the batch value without overshooting.

The update is bookkeeping, not something the network learns from. It is written into the buffer in place and wrapped in `with t.no_grad():`. `with` opens a block in which a context is active and closes it at the end of the block; `t.no_grad()` is the context in which autograd stops recording.

```python
running=t.tensor([2.,6.])
with t.no_grad():
    running.copy_(
        (1-momentum)*running+momentum*batch_mean)
print(running)
# Hidden checks
assert running.tolist()==[2.5,5.]
```

Why it matters: the batch mean was computed from `x`, which may carry a gradient graph. Writing it into the buffer while recording would splice that graph into the buffer, and the next step would try to backpropagate into the previous batch. Only the update goes inside `no_grad`; the normalized output keeps its gradient path.

## Worked example: Updating running statistics over two batches

The problem: the batch from the last example has channel means `[4, 2]` and population variances `[5, 4]`. The buffers start at mean `[0, 1]` and variance `[1, 1]`, with `momentum = 0.5`. Find the running variance after one update, and the running mean after one and after two updates with the same batch.

The idea: one moving-average step per update, each starting from the last result. Map the givens: two channels, so every vector is `(2,)`.

```python
import torch as t
x=t.tensor([[[[5.,7.]],[[0.,4.]]],
            [[[1.,3.]],[[4.,0.]]]])
mean=x.mean(dim=(0,2,3))
var=((x-mean[None,:,None,None])**2).mean(dim=(0,2,3))
rm=t.tensor([0.,1.])
rv=t.tensor([1.,1.])
momentum=.5
print(mean, var)
# Hidden checks
assert mean.tolist()==[4.,2.] and var.tolist()==[5.,4.]
```

Running variance after one update: halfway from `[1, 1]` to `[5, 4]`.

```python
print((1-momentum)*rv+momentum*var)
# Hidden checks
assert ((1-momentum)*rv+momentum*var).tolist()==[3.,2.5]
```

Running mean, first update: halfway from `[0, 1]` to `[4, 2]`, which is `[2, 1.5]`.

```python
first=(1-momentum)*rm+momentum*mean
print(first)
# Hidden checks
assert first.tolist()==[2.,1.5]
```

Second update, from `first`, not from the original buffer: halfway again, `[3, 1.75]`.

```python
second=(1-momentum)*first+momentum*mean
print(second)
# Hidden checks
assert second.tolist()==[3.,1.75]
```

In a module both writes go into the buffers in place, under `no_grad`.

```python
with t.no_grad():
    rm.copy_((1-momentum)*rm+momentum*mean)
    rv.copy_((1-momentum)*rv+momentum*var)
print(rm, rv)
# Hidden checks
assert rm.tolist()==[2.,1.5] and rv.tolist()==[3.,2.5]
```

After one batch the buffers hold mean `[2, 1.5]` and variance `[3, 2.5]`; a second identical batch moves the mean to `[3, 1.75]`.

## Faded practice

### q1299
Return the updated running mean after this batch. x: float (batch,channels,height,width); rm: running mean (channels,); momentum in (0,1]. Variance is the population variance.

```python starter
import torch as t

def solve(x,rm,momentum):
    pass
```

```python solution
import torch as t

def solve(x,rm,momentum):
    return (1-momentum)*rm+momentum*x.mean(dim=(0,2,3))
```

## Concept: Training uses the batch; evaluation uses the memory

A module carries a flag, `self.training`. `m.train()` sets it to `True` and `m.eval()` sets it to `False`, and BatchNorm's forward branches on it.

```python
import torch as t
m=t.nn.Module()
m.eval()
if m.training:
    label="batch statistics"
else:
    label="running statistics"
print(label)
# Hidden checks
assert label=="running statistics"
```

In training mode it normalizes with the current batch's statistics and updates the running buffers. In evaluation mode it normalizes with the running buffers and changes nothing. The scale `g` and shift `b` apply the same way in both.

Why two modes: training wants the batch's actual distribution. Evaluation wants each prediction to depend only on its own input; with batch statistics, one image's output would change with whichever images share its batch, and a batch of one image would be normalized against itself alone, erasing its overall brightness and contrast.

In evaluation every statistic is fixed, so the whole step is one multiply and one add per channel. Expanding `(x - rm) / sqrt(rv + eps) · g + b` gives `x · scale + offset` with `scale = g / sqrt(rv + eps)` and `offset = b - rm · scale`.

```python
g=t.tensor([2.]); b=t.tensor([1.])
rm=t.tensor([3.]); rv=t.tensor([4.]); eps=1e-5
scale=g/t.sqrt(rv+eps)
offset=b-rm*scale
print(scale, offset)
# Hidden checks
assert t.allclose(scale,t.tensor([1.]),atol=1e-5)
assert t.allclose(offset,t.tensor([-2.]),atol=1e-4)
```

## Worked example: Normalizing one batch in both modes and folding evaluation into a scale and offset

The problem: one image, two channels, pixels `[1, 3]` and `[2, 6]`. Running mean `[1, 2]`, running variance `[4, 16]`, `g = [2, 0.5]`, `b = [0, 1]`, `eps = 1e-5`. Find the evaluation output and its spatial mean, the training output, training minus evaluation, and the evaluation scale and offset per channel.

The idea: same formula, two sources of statistics. Map the givens: `x` is `(1, 2, 1, 2)`; every vector is `(2,)` and is lined up with axis `1`.

Evaluation uses the buffers: channel `0` maps `1, 3` to `0, 2`; channel `1` maps `2, 6` to `1, 1.5`.

```python
import torch as t
x=t.tensor([[[[1.,3.]],[[2.,6.]]]])
rm=t.tensor([1.,2.]); rv=t.tensor([4.,16.])
g=t.tensor([2.,.5]); b=t.tensor([0.,1.])
eps=1e-5
c=lambda v:v[None,:,None,None]
ev=(x-c(rm))/t.sqrt(c(rv)+eps)*c(g)+c(b)
print(ev)
# Hidden checks
assert t.allclose(ev,t.tensor([[[[0.,2.]],[[1.,1.5]]]]),atol=1e-4)
```

`c` is a small helper that lines a vector up with axis `1`. Averaging the evaluation output over both spatial axes gives one number per example and channel.

```python
print(ev.mean(dim=(2,3)))
# Hidden checks
assert t.allclose(ev.mean(dim=(2,3)),t.tensor([[1.,1.25]]),atol=1e-4)
```

Training uses the batch's own mean `[2, 4]` and variance `[1, 4]`.

```python
mean=x.mean(dim=(0,2,3))
var=((x-c(mean))**2).mean(dim=(0,2,3))
tr=(x-c(mean))/t.sqrt(c(var)+eps)*c(g)+c(b)
print(mean, var)
print(tr)
# Hidden checks
assert t.allclose(tr,t.tensor([[[[-2.,2.]],[[.5,1.5]]]]),atol=1e-4)
```

Same input, different output: the difference is the flag at work.

```python
print(tr-ev)
# Hidden checks
assert t.allclose(tr-ev,t.tensor([[[[-2.,0.]],[[-.5,0.]]]]),atol=1e-4)
```

The evaluation step as one multiply and one add: `scale = g / sqrt(rv + eps)`, `offset = b - rm · scale`. Applying them reproduces `ev`.

```python
scale=g/t.sqrt(rv+eps)
offset=b-rm*scale
print(scale, offset)
print(x*c(scale)+c(offset))
# Hidden checks
assert t.allclose(x*c(scale)+c(offset),ev,atol=1e-5)
assert t.allclose(offset,t.tensor([-1.,.75]),atol=1e-4)
```

Evaluation gives `[[0, 2], [1, 1.5]]` with scale `[1, 0.125]` and offset `[-1, 0.75]`; training gives `[[-2, 2], [0.5, 1.5]]`.

## Faded practice

### q1300
Return evaluation-mode normalized and affine-transformed x. x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0. Variance is the population variance.

```python starter
import torch as t

def solve(x,g,b,rm,rv,eps):
    pass
```

```python solution
import torch as t

def solve(x,g,b,rm,rv,eps):
    mean=rm
    var=rv
    z=(x-mean[None,:,None,None])/t.sqrt(var[None,:,None,None]+eps)
    y=z*g[None,:,None,None]+b[None,:,None,None]
    return y
```

## Solo practice

### q1307
Return the effective scale per channel for evaluation: the multiplier that converts each input value into output before adding a constant offset. g: scale (channels,); rv: running variance (channels,); eps > 0.

### q460
Reshape a per-channel vector so it lines up with dim 1 of a (B, C, H, W) tensor.

### q1303
Return population variance of each input channel, shape (channels,). x: float (batch,channels,height,width).

### q1304
Return the updated running variance after this batch. x: float (batch,channels,height,width); rv: running variance (channels,); momentum in (0,1]. Variance is the population variance.

### q1306
Return the running mean after observing this same batch twice. Each update uses the result of the previous update. x: float (batch,channels,height,width); rm: running mean (channels,); momentum in (0,1]. Variance is the population variance.

### q1308
Return the effective offset per channel for evaluation, so output equals input times effective scale plus this offset. g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0.

### q1301
Return the training-mode BatchNorm output followed by ReLU, preserving the shape of x. x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); eps > 0. Variance is the population variance.

### q1302
Return the evaluation-mode BatchNorm output averaged over both spatial axes, shape (batch,channels). x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0. Variance is the population variance.

### q459
Normalise, scale and shift a (B, C, H, W) tensor with four per-channel vectors reshaped to (1, C, 1, 1).

### q1305
Return the training-mode BatchNorm output minus the evaluation-mode output for the same input, preserving the shape of x. x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0. Variance is the population variance.

### q1309
Return training-mode channel means and population variances after the affine transform, shape (2,channels), means first. x: float (batch,channels,height,width); g: scale (channels,); b: shift (channels,); eps > 0. Variance is the population variance.

## Integrated practice

### q1310
Implement a stateful BatchNorm module. Its training forward must update the running statistics once per call; evaluation must leave every buffer unchanged. g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0; momentum in (0,1]. Return a new training-mode module whose parameters are weight and bias and whose buffers are running_mean, running_var and num_batches_tracked; normalize with the population variance and use it for the running update too.

### q1311
Implement a stateful BatchNorm module whose forward also applies ReLU after the affine step, as a ResNet block does. g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0; momentum in (0,1]. Return a new training-mode module whose parameters are weight and bias and whose buffers are running_mean, running_var and num_batches_tracked; normalize with the population variance and use it for the running update too.

### q1312
Implement a stateful BatchNorm module whose forward ends with global average pooling, returning shape (batch,channels). g: scale (channels,); b: shift (channels,); rm: running mean (channels,); rv: running variance (channels,); eps > 0; momentum in (0,1]. Return a new training-mode module whose parameters are weight and bias and whose buffers are running_mean, running_var and num_batches_tracked; normalize with the population variance and use it for the running update too.

## Misconceptions

- **Statistics are per image.** They are per channel, pooled over every example in the batch and every pixel; a per-image mean would erase the difference between a bright image and a dark one.
- **Variance uses `n-1`.** BatchNorm uses the population variance; `x.var()`'s default correction gives a different number.
- **Evaluation mode still updates the buffers.** It reads them and leaves them alone; only training mode writes.
- **The running update is part of the gradient path.** It is bookkeeping done under `no_grad`; the normalized output, not the buffer write, is what gradients flow through.
