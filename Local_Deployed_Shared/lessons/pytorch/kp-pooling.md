---
kc: cnn.pooling
title: Pooling
new_syntax: []
concepts: [global-pool, local-max]
supporting: ['cnn.convolution-2d', 'torch.axis-reductions', 'torch.argmin-argmax', 'tensor.row-normalization']
previews: []
faded: [1265, 1268, 1266, 1267]
guided: []
independent: [1273, 418, 1277, 1269, 1271, 1272, 1276, 1275, 1274, 1270]
integrated: [1278, 1279, 1280]
---

## Concept: A spatial summary keeps examples and channels apart

A feature map is `(batch, channels, height, width)`. At the end of a network, a classifier head wants one VECTOR per example: one number per channel. Global pooling gets there by summarising each channel's whole image into one number.

Global average pooling is the mean over the two spatial axes, `x.mean(dim=(2, 3))`, shape `(batch, channels)`.

```python
import torch as t
x=t.tensor([[[[1.,3.],[5.,7.]],[[2.,2.],[4.,4.]]]])
print(x.mean(dim=(2,3)))
# Hidden checks
assert x.mean(dim=(2,3)).tolist()==[[4.,3.]]
```

Only axes `2` and `3`. Averaging over axis `0` would blend different images; averaging over axis `1` would blend different feature detectors. Pooling has no weights: it is a fixed summary.

The mean asks "how much of this feature appeared across the image"; the global MAXIMUM asks "did it appear strongly anywhere". `max` takes one axis at a time, so reduce columns (`dim=3`), then rows (`dim=2`), keeping the values with `[0]` each time. `amax(dim=(2, 3))` does both in one call.

```python
print(x.max(dim=3)[0].max(dim=2)[0])
print(x.amax(dim=(2,3)))
# Hidden checks
assert x.max(dim=3)[0].max(dim=2)[0].tolist()==[[7.,4.]]
assert t.equal(x.amax(dim=(2,3)),x.max(dim=3)[0].max(dim=2)[0])
```

Any per-pixel quantity can be summarised the same way: compute it elementwise, then take the spatial mean. Fraction of pixels above a threshold, here `3`: the Boolean `x > 3` as floats, averaged (with `0` as the threshold, it is the fraction of positive pixels). Root-mean-square: square, average, square root.

```python
print((x>3).to(x.dtype).mean(dim=(2,3)))
print(t.sqrt((x*x).mean(dim=(2,3))))
# Hidden checks
assert (x>3).to(x.dtype).mean(dim=(2,3)).tolist()==[[.5,.5]]
```

WHERE the maximum sits: merge the two spatial axes into one with `reshape(b, c, -1)`, then `argmax(dim=2)`. The index counts row by row (row-major), so row `= i // W` and column `= i % W`.

```python
f=x.reshape(1,2,-1)
print(f.argmax(dim=2))
print(f.argmax(dim=2)//2, f.argmax(dim=2)%2)
# Hidden checks
assert f.argmax(dim=2).tolist()==[[3,2]]
```

The pooled result is an ordinary `(batch, channels)` table, so row operations from earlier apply along `dim=1`: subtract each example's mean over channels, or divide by each example's length.

```python
g=x.mean(dim=(2,3))
print(g-g.mean(dim=1,keepdim=True))
print(g/g.norm(dim=1,keepdim=True))
# Hidden checks
assert (g-g.mean(dim=1,keepdim=True)).tolist()==[[.5,-.5]]
```

## Worked example: Summarising every channel of a batch

The problem: two examples with two `2 × 3` channels each. Example `0`, channel `0` is `[[1, -2, 3], [0, 4, -1]]`, channel `1` is all `2`s; example `1` is blank. For every example and channel find the spatial mean, maximum, minimum, range, maximum minus mean, fraction of positive pixels, root-mean-square, and the row-major position of the maximum. Then centre each example's mean features across channels and scale them to unit length.

The idea: one spatial reduction per question, `(2, 2, 2, 3) → (2, 2)`. Map the givens: `b = 2`, `c = 2`, `H = 2`, `W = 3`.

```python
import torch as t
x=t.zeros(2,2,2,3)
x[0,0]=t.tensor([[1.,-2.,3.],[0.,4.,-1.]])
x[0,1]=2.
g=x.mean(dim=(2,3))
print(g)
# Hidden checks
assert t.allclose(g,t.tensor([[5/6,2.],[0.,0.]]))
```

Maximum and minimum: one axis at a time. Their difference is the range; maximum minus mean says how far the peak stands above the average.

```python
mx=x.max(dim=3)[0].max(dim=2)[0]
mn=x.min(dim=3)[0].min(dim=2)[0]
print(mx, mn)
print(mx-mn, mx-g)
# Hidden checks
assert mx.tolist()==[[4.,2.],[0.,0.]]
assert (mx-mn).tolist()==[[6.,0.],[0.,0.]]
```

Fraction positive: `3` of channel `0`'s `6` pixels. Root-mean-square: `sqrt((1 + 4 + 9 + 0 + 16 + 1) / 6)`.

```python
print((x>0).to(x.dtype).mean(dim=(2,3)))
print(t.sqrt((x*x).mean(dim=(2,3))))
# Hidden checks
assert (x>0).to(x.dtype).mean(dim=(2,3)).tolist()==[[.5,1.],[0.,0.]]
assert t.allclose(t.sqrt((x*x).mean(dim=(2,3)))[0],t.tensor([(31/6)**.5,2.]))
```

Position of the maximum. Channel `0`'s `4` is at flat index `4`: row `4 // 3 = 1`, column `4 % 3 = 1`. Flat channels tie everywhere, and ties choose the first, index `0`.

```python
print(x.reshape(2,2,-1).argmax(dim=2))
# Hidden checks
assert x.reshape(2,2,-1).argmax(dim=2).tolist()==[[4,0],[0,0]]
```

Centred across channels: each example's mean over its two channels, kept as `(2, 1)`, subtracted.

```python
print(g-g.mean(dim=1,keepdim=True))
# Hidden checks
assert t.allclose((g-g.mean(dim=1,keepdim=True))[0],t.tensor([-7/12,7/12]))
```

Unit length: divide each row by its norm. The blank example's norm is `0`, so divide by `1` there and it stays zero, not `nan`.

```python
n=g.norm(dim=1,keepdim=True)
u=g/t.where(n>0,n,t.ones_like(n))
print(n.flatten(), u)
# Hidden checks
assert t.allclose(u[0],t.tensor([5/13,12/13])) and u[1].tolist()==[0.,0.]
```

Example `0` averages `5/6` and `2` on its two channels, peaks at `4` (row `1`, column `1`) and `2`, and its unit feature vector is `[5/13, 12/13]`; the blank example gives zeros throughout.

## Faded practice

### q1265
Return global spatial average, shape (batch,channels). x: float (batch,channels,height,width).

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    return x.mean(dim=(2,3))
```

### q1268
Return each channel’s spatial maximum, shape (batch,channels). x: float (batch,channels,height,width).

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    return x.max(dim=3)[0].max(dim=2)[0]
```

## Concept: Local maxima need a neutral boundary

Local max pooling keeps a coarse layout: each output is the largest value in one `k × k` window, with windows placed by a stride, exactly as convolution places them. Output size follows the same `1 + (H + 2P - k) // S` rule, and the window view is convolution's six-axis one.

```python
import torch as t
x=t.arange(16.).reshape(1,1,4,4)
bs,cs,hs,ws=x.stride()
win=x.as_strided((1,1,2,2,2,2),
                 (bs,cs,2*hs,2*ws,hs,ws))
print(win[0,0,0,1])
# Hidden checks
assert win[0,0,0,1].tolist()==[[2.,3.],[6.,7.]]
```

The reduction is a maximum over the two kernel axes, `dim=5` then `dim=4`. Channels are never combined. Here each `2 × 2` block's maximum is its bottom-right value.

```python
print(win.max(dim=5)[0].max(dim=4)[0])
# Hidden checks
assert win.max(dim=5)[0].max(dim=4)[0].tolist()==[[[[5.,7.],[13.,15.]]]]
```

Padding cannot be zero. A window over only negative activations should return its largest negative value, but a zero pad beats every negative and wins. Pad with `-inf`, which can never be the maximum: `t.full(shape, float("-inf"))`, then write `x` into the interior.

```python
v=t.tensor([-4.,-2.])
pad=t.full((4,),float("-inf"))
pad[1:3]=v
print(pad.as_strided((3,2),(1,1)).max(dim=1)[0])
# Hidden checks
assert pad.as_strided((3,2),(1,1)).max(dim=1)[0].tolist()==[-4.,-2.,-2.]
```

The same rule for a MINIMUM pool flips the sign: pad with `+inf`, which can never be the minimum. The neutral pad is whatever loses the reduction.

Pooling with stride `2` halves the resolution while keeping each neighbourhood's strongest response, so later layers see a wider context per pixel.

## Worked example: Computing a padded max pool of a negative image

The problem: a `3 × 4` image of negative values, `2 × 2` windows, stride `2`, padding `1`. Find the output size, the padded image, the max-pooled map, what zero padding would wrongly give, the min-pooled map, and the mean of the max-pooled map.

The idea: neutral pad, six-axis windows, reduce the two kernel axes. Map the givens: `H = 3`, `W = 4`, `k = 2`, `S = 2`, `P = 1`.

Output size: rows `1 + (3 + 2 - 2) // 2 = 2`, columns `1 + (4 + 2 - 2) // 2 = 3`.

```python
import torch as t
x=t.tensor([[[[-3.,-1.,-4.,-2.],[-5.,-6.,-1.,-8.],
              [-2.,-7.,-3.,-9.]]]])
k,s,p=2,2,1
b,c,h,w=x.shape
oh=1+(h+2*p-k)//s
ow=1+(w+2*p-k)//s
print(oh, ow)
# Hidden checks
assert (oh,ow)==(2,3)
```

The `-inf` border, `5 × 6`, with `x` in rows `1`–`3`, columns `1`–`4`. `dtype=x.dtype` makes the border the same float type as the image, so the write into it keeps every value.

```python
xx=t.full((b,c,h+2*p,w+2*p),float("-inf"),
          dtype=x.dtype)
xx[:,:,p:p+h,p:p+w]=x
print(xx[0,0])
# Hidden checks
assert xx[0,0,1].tolist()[1:5]==[-3.,-1.,-4.,-2.]
```

Windows from the padded tensor's strides, output-position strides doubled. Window `(1, 1)` covers padded rows `2`–`3`, columns `2`–`3`.

```python
bs,cs,hs,ws=xx.stride()
win=xx.as_strided((b,c,oh,ow,k,k),
                  (bs,cs,s*hs,s*ws,hs,ws))
print(win[0,0,1,1])
# Hidden checks
assert win[0,0,1,1].tolist()==[[-6.,-1.],[-7.,-3.]]
```

Maximum over the kernel axes. The corner window holds `-inf` three times and `-3` once, so it returns `-3`.

```python
y=win.max(dim=5)[0].max(dim=4)[0]
print(y)
# Hidden checks
import torch.nn.functional as F
assert t.equal(y,F.max_pool2d(x,2,2,1))
```

The same windows over a ZERO border: every edge window now reports `0`, a value that is not in the image.

```python
z=t.zeros(b,c,h+2*p,w+2*p)
z[:,:,p:p+h,p:p+w]=x
zw=z.as_strided((b,c,oh,ow,k,k),
                (bs,cs,s*hs,s*ws,hs,ws))
print(zw.max(dim=5)[0].max(dim=4)[0])
# Hidden checks
assert zw.max(dim=5)[0].max(dim=4)[0][0,0,0].tolist()==[0.,0.,0.]
```

Minimum pooling: `+inf` border, `min` over the kernel axes.

```python
xi=t.full((b,c,h+2*p,w+2*p),float("inf"),
          dtype=x.dtype)
xi[:,:,p:p+h,p:p+w]=x
wi=xi.as_strided((b,c,oh,ow,k,k),
                 (bs,cs,s*hs,s*ws,hs,ws))
print(wi.min(dim=5)[0].min(dim=4)[0])
# Hidden checks
assert wi.min(dim=5)[0].min(dim=4)[0].tolist()==[[[[-3.,-4.,-2.],[-5.,-7.,-9.]]]]
```

Where the pooled map peaks: merge its spatial axes and take `argmax(dim=2)`. The value `-1` appears at flat indices `1` and `4`; ties choose the first, so `1`, which is row `1 // 3 = 0`, column `1 % 3 = 1`.

```python
print(y.reshape(b,c,-1).argmax(dim=2))
# Hidden checks
assert y.reshape(b,c,-1).argmax(dim=2).tolist()==[[1]]
```

A global summary of the pooled map is one more reduction over its spatial axes.

```python
print(y.mean(dim=(2,3)))
# Hidden checks
assert t.allclose(y.mean(dim=(2,3)),t.tensor([[-17/6]]))
```

The max-pooled map is `[[-3, -1, -2], [-2, -1, -8]]`, mean `-17/6`; zero padding would have put false `0`s on every edge window.

## Faded practice

### q1266
Return local max pooling with stride s and padding p. x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

```python starter
import torch as t

def solve(x,k,s,p):
    pass
```

```python solution
import torch as t

def solve(x,k,s,p):
    b,c,h,w=x.shape
    xx=t.full((b,c,h+2*p,w+2*p),float("-inf"),dtype=x.dtype)
    xx[:,:,p:p+h,p:p+w]=x
    bs,cs,hs,ws=xx.stride()
    win=xx.as_strided((b,c,1+(h+2*p-k)//s,1+(w+2*p-k)//s,k,k),(bs,cs,s*hs,s*ws,hs,ws))
    y=win.max(dim=5)[0].max(dim=4)[0]
    return y
```

### q1267
Return positive parts of locally pooled values. x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

```python starter
import torch as t

def solve(x,k,s,p):
    pass
```

```python solution
import torch as t

def solve(x,k,s,p):
    b,c,h,w=x.shape
    xx=t.full((b,c,h+2*p,w+2*p),float("-inf"),dtype=x.dtype)
    xx[:,:,p:p+h,p:p+w]=x
    bs,cs,hs,ws=xx.stride()
    win=xx.as_strided((b,c,1+(h+2*p-k)//s,1+(w+2*p-k)//s,k,k),(bs,cs,s*hs,s*ws,hs,ws))
    y=win.max(dim=5)[0].max(dim=4)[0]
    return y.clamp(min=0)
```

## Solo practice

### q1273
Return the fraction of positive pixels in each example/channel, shape (batch,channels). x: float (batch,channels,height,width).

### q418
Collapse each channel's spatial map to one number: a (B, C, H, W) map becomes (B, C).

### q1277
Return the root-mean-square activation over height and width per example and channel, shape (batch,channels). x: float (batch,channels,height,width).

### q1269
Return the global average features with the mean across channels removed for each example, shape (batch,channels). x: float (batch,channels,height,width).

### q1271
Return the spatial range (maximum minus minimum over height and width) of each channel, shape (batch,channels). x: float (batch,channels,height,width).

### q1272
Return each channel's spatial maximum minus its spatial mean, shape (batch,channels). x: float (batch,channels,height,width).

### q1276
Return each example's vector of channel means (global average pooling) divided by its Euclidean norm, shape (batch,channels). A zero vector stays zero. x: float (batch,channels,height,width).

### q1275
Return each channel’s spatial maximum location as a flattened row-major index, shape (batch,channels). Ties choose first. x: float (batch,channels,height,width).

### q1274
Return global averages of locally max-pooled maps, shape (batch,channels). x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

### q1270
Return local MIN pooling with kernel k, stride s and padding p: the smallest value in every window, where padded positions never win. x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

## Integrated practice

### q1278
Return concatenated global means and global maxima of locally max-pooled maps, shape (batch,2*channels), means first. x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

### q1279
Return the change in channelwise spatial means caused by local max pooling, shape (batch,channels): pooled mean minus original mean. x: float (batch,channels,height,width); k: square kernel size; s: stride; p: zero padding on every side, 0 ≤ p ≤ k//2. The kernel fits the padded image.

### q1280
Return a float mask marking every spatial maximum in each example/channel, preserving x shape and dtype; keep all ties. x: float (batch,channels,height,width).

## Misconceptions

- **Global pooling returns one number per image.** It returns one per channel per image, shape `(batch, channels)`.
- **Zero padding is fine for max pooling.** A zero beats every negative activation; pad with `-inf`.
- **Pooling reduces the channel axis.** It never does; channels are distinct features and stay separate.
- **`x.max(dim=(2, 3))` works like `mean`.** `max` takes one axis at a time; reduce twice and index `[0]` for the values.
