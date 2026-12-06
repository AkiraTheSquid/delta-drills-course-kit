---
kc: cnn.convolution-2d
title: 2-D convolution
new_syntax: ['torch.nn.functional.conv2d']
concepts: [six-axes, functional-api]
supporting: ['cnn.convolution-1d', 'cnn.module-state', 'torch.stack-concat-interleave', 'torch.sorting', 'tensor.row-normalization']
previews: []
faded: [1251, 1249, 1252, 1250]
guided: []
independent: [405, 406, 408, 409, 416, 1253, 1254, 1256, 1257, 1259, 1258, 1255, 1260, 1261]
integrated: [1262, 1263, 1264]
---

## Concept: An image window has two spatial axes

A 2-D convolution is the 1-D one with a second spatial axis everywhere. The input is `(batch, in_channels, height, width)` and the filter bank is `(out_channels, in_channels, kh, kw)`: each filter is a small `kh × kw` block of weights for every input channel.

Output size is the 1-D count, once per spatial axis: rows `1 + (H + 2P - kh) // S`, columns `1 + (W + 2P - kw) // S`. A `3 × 5` image with a `2 × 3` kernel, no padding, stride `1`, gives `2` rows and `3` columns.

```python
import torch as t
x=t.arange(1.,16.).reshape(1,1,3,5)
w=t.ones(1,1,2,3)
oh=1+(x.shape[2]-w.shape[2])//1
ow=1+(x.shape[3]-w.shape[3])//1
print(oh, ow)
# Hidden checks
assert (oh,ow)==(2,3)
```

The window view has SIX axes: batch, input channel, output row, output column, kernel row, kernel column. Its strides come from the input's four: `(bs, cs, S*hs, S*ws, hs, ws)`. Moving one output row jumps `S` image rows; moving one kernel row is one image row; columns likewise.

```python
bs,cs,hs,ws=x.stride()
win=x.as_strided((1,1,oh,ow,2,3),(bs,cs,hs,ws,hs,ws))
print(x.stride())
print(win[0,0,1,2])
# Hidden checks
assert win[0,0,1,2].tolist()==[[8.,9.,10.],[13.,14.,15.]]
```

Window `(1, 2)` is the bottom-right `2 × 3` patch. The einsum multiplies each window by each filter and sums over input channel and both kernel axes, `c i j`, leaving `(b, o, h, w)`.

```python
import einops
y=einops.einsum(win,w,
                "b c h w i j, o c i j -> b o h w")
print(y)
# Hidden checks
assert y.tolist()==[[[[27.,33.,39.],[57.,63.,69.]]]]
```

Rectangles matter: with a `3 × 3` kernel on a square image, swapping rows and columns gives the same shape and hides the bug. A `2 × 3` kernel on a `3 × 5` image does not.

Padding works as in 1-D, on both spatial axes: allocate zeros of the padded size, write `x` into the interior, and read strides from the PADDED tensor.

```python
xx=t.zeros(1,1,3+2,5+2)
xx[:,:,1:4,1:6]=x
print(xx[0,0,:2])
# Hidden checks
assert xx[0,0,0].sum()==0 and xx[0,0,1,1]==1.
```

## Worked example: Convolving a two-channel image by hand with stride and padding

The problem: a `3 × 4` image with two channels, and two `2 × 3` filters. Filter `0` sums the top kernel row of channel `0` and the bottom kernel row of channel `1`; filter `1` is a left-minus-right edge detector on channel `0`. Use stride `2`, padding `1`. Find the output size, the padded image, the windows, the convolution, then the convolution with each filter shifted to zero total, and with each window shifted to zero mean.

The idea: pad, take six-axis strided windows, one einsum. Map the givens: `b = 1`, `c = 2`, `H = 3`, `W = 4`, `o = 2`, `kh = 2`, `kw = 3`, `S = 2`, `P = 1`.

Output size: rows `1 + (3 + 2 - 2) // 2 = 2`, columns `1 + (4 + 2 - 3) // 2 = 2`.

```python
import torch as t
import einops
x=t.tensor([[[[1.,2.,0.,1.],[0.,1.,3.,2.],
              [2.,0.,1.,1.]],
             [[1.,0.,1.,0.],[2.,1.,0.,1.],
              [0.,1.,1.,2.]]]])
w=t.tensor([[[[1.,1.,1.],[0.,0.,0.]],
             [[0.,0.,0.],[1.,1.,1.]]],
            [[[1.,0.,-1.],[1.,0.,-1.]],
             [[0.,0.,0.],[0.,0.,0.]]]])
s,p=2,1
b,c,h,width=x.shape
o,_,kh,kw=w.shape
oh=1+(h+2*p-kh)//s
ow=1+(width+2*p-kw)//s
print(oh, ow)
# Hidden checks
assert (oh,ow)==(2,2)
```

Pad both spatial axes: zeros of size `5 × 6`, with `x` written into rows `1` to `3` and columns `1` to `4`.

```python
xx=t.zeros((b,c,h+2*p,width+2*p))
xx[:,:,p:p+h,p:p+width]=x
print(xx[0,0])
# Hidden checks
assert xx[0,0,1].tolist()==[0.,1.,2.,0.,1.,0.]
```

Windows from the padded tensor's strides `(60, 30, 6, 1)`; only the output-position strides are multiplied by `s`. Window `(1, 1)` covers padded rows `2`–`3`, columns `2`–`4`, in both channels.

```python
bs,cs,hs,ws=xx.stride()
win=xx.as_strided((b,c,oh,ow,kh,kw),
                  (bs,cs,s*hs,s*ws,hs,ws))
print(win.shape)
print(win[0,:,1,1])
# Hidden checks
assert win[0,0,1,1].tolist()==[[1.,3.,2.],[0.,1.,1.]]
```

The convolution: sum over `c i j`. Filter `0` at window `(1, 1)` is `1 + 3 + 2` from channel `0` plus `1 + 1 + 2` from channel `1`: `10`.

```python
y=einops.einsum(win,w,
                "b c h w i j, o c i j -> b o h w")
print(y)
# Hidden checks
import torch.nn.functional as F
assert t.equal(y,F.conv2d(x,w,stride=2,padding=1))
assert y[0,0].tolist()==[[1.,1.],[2.,10.]]
```

A filter with zero total: subtract each filter's mean over everything it owns, `(c, kh, kw)` = `dim=(1, 2, 3)`, kept as `(o, 1, 1, 1)` so it broadcasts. The means are `0.5` and `0`; filter `1` already sums to zero and is unchanged.

```python
wz=w-w.mean(dim=(1,2,3),keepdim=True)
print(wz.sum(dim=(1,2,3)))
yz=einops.einsum(win,wz,
                 "b c h w i j, o c i j -> b o h w")
print(yz)
# Hidden checks
assert t.allclose(wz.sum(dim=(1,2,3)),t.zeros(2))
assert yz[0,0].tolist()==[[-1.,-1.],[-1.5,3.]]
```

Windows with zero mean: each window's mean over input channel and both kernel axes, `dim=(1, 4, 5)`, padding zeros included, subtracted before the einsum.

```python
pm=win.mean(dim=(1,4,5),keepdim=True)
wc=win-pm
yc=einops.einsum(wc,w,
                 "b c h w i j, o c i j -> b o h w")
print(yc)
# Hidden checks
assert t.allclose(yc,yz)
```

Same numbers, and not by luck: subtracting the filter's mean `w̄` gives `Σ(w - w̄)·x = Σw·x - w̄·Σx`, and subtracting the window's mean `x̄` gives `Σw·(x - x̄) = Σw·x - x̄·Σw`. Both remove `n · w̄ · x̄`, where `n = c·kh·kw`.

The output is `(1, 2, 2, 2)`: filter `0` gives `[[1, 1], [2, 10]]`, filter `1` gives `[[-2, 1], [-1, -2]]`; centring either way turns filter `0`'s map into `[[-1, -1], [-1.5, 3]]`.

## Faded practice

### q1251
Return x with p zeros added on every side of both spatial axes. x: float (batch,in_channels,height,width); p: zero padding on every side.

```python starter
import torch as t

def solve(x,p):
    pass
```

```python solution
import torch as t

def solve(x,p):
    b,c,h,width=x.shape
    y=t.zeros((b,c,h+2*p,width+2*p),dtype=x.dtype)
    y[:,:,p:p+h,p:p+width]=x
    return y
```

### q1249
Return the image convolution with stride s and padding p. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

```python starter
import torch as t
import einops

def solve(x,w,s,p):
    pass
```

```python solution
import torch as t
import einops

def solve(x,w,s,p):
    b,c,h,width=x.shape
    o,_,kh,kw=w.shape
    xx=t.zeros((b,c,h+2*p,width+2*p),dtype=x.dtype)
    xx[:,:,p:p+h,p:p+width]=x
    bs,cs,hs,ws=xx.stride()
    oh=1+(h+2*p-kh)//s
    ow=1+(width+2*p-kw)//s
    win=xx.as_strided((b,c,oh,ow,kh,kw),(bs,cs,s*hs,s*ws,hs,ws))
    y=einops.einsum(win,w,"b c h w i j, o c i j -> b o h w")
    return y
```

## Concept: The library function performs the same convolution

`torch.nn.functional.conv2d(x, w, stride=s, padding=p)`, imported as `F.conv2d`, computes exactly the windowed einsum: same axes, same size formula, zeros on every side, no filter flip. The hand-built version is how to check it; once they agree, the library call is the fast path.

```python
import torch as t
import torch.nn.functional as F
import einops
x=t.arange(1.,16.).reshape(1,1,3,5)
w=t.ones(1,1,2,3)
bs,cs,hs,ws=x.stride()
win=x.as_strided((1,1,2,3,2,3),(bs,cs,hs,ws,hs,ws))
y=einops.einsum(win,w,
                "b c h w i j, o c i j -> b o h w")
print(F.conv2d(x,w))
# Hidden checks
assert t.equal(F.conv2d(x,w),y)
```

It takes the weight on every call and stores nothing: that is what makes it a FUNCTION. A `Conv2d` module is the wrapper that keeps `w` as a trainable parameter and calls the function; ARENA's version has no bias because the BatchNorm after it supplies its own offset.

The output shape is `(b, o, oh, ow)`: batch from `x`, channels from the number of filters, spatial sizes from the formula. Padding `(k - 1) // 2` on an odd `k × k` kernel at stride `1` keeps the size: `1 + (H + k - 1 - k) // 1 = H`.

```python
x=t.ones(2,3,7,6)
w=t.ones(4,3,5,5)
print(F.conv2d(x,w,padding=(5-1)//2).shape)
# Hidden checks
assert F.conv2d(x,w,padding=2).shape==(2,4,7,6)
```

Each output value is one dot product of a filter with a window: `c · kh · kw` multiplications, the layer's fan-in. The weights number `o` times that, plus `o` if each filter has a bias. Output channels set how MANY filters there are, not how many values each reads.

```python
print(3*5*5, w[0].numel())
print(w.numel(), w.numel()+4)
# Hidden checks
assert w[0].numel()==75 and w.numel()==300
```

A feature map `(b, o, h, w)` is read with reductions, and each reduction names the axes it removes: `mean(dim=(2, 3))` averages over positions, leaving `(b, o)`; `amax(dim=(0, 2, 3))` takes each channel's maximum over examples and positions, leaving `(o,)`. `keepdim=True` keeps the removed axes as size `1`, so the result can be subtracted from the map.

```python
y=t.tensor([[[[1.,2.],[3.,6.]]]])
print(y.mean(dim=(2,3)), y.amax(dim=(0,2,3)))
print(y-y.mean(dim=(2,3),keepdim=True))
# Hidden checks
assert y.mean(dim=(2,3)).tolist()==[[3.]]
assert (y-y.mean(dim=(2,3),keepdim=True)).sum()==0
```

## Worked example: Sizing a conv layer and reading its feature maps

The problem: a batch of two `3 × 3` images with two channels; the second image is blank. Two `3 × 3` filters: filter `0` adds the centre pixel of both channels, filter `1` is left-minus-right on channel `0`. Stride `1` with "same" padding. Find the padding, the output shape, the fan-in and parameter count, then the feature maps and, per map: the upper-left value, the mean, each channel's maximum, the minimum and maximum side by side, the maps centred to zero mean, and each channel's share of the example's energy.

The idea: size the layer by formula, run `F.conv2d`, then answer each question with one reduction. Map the givens: `b = 2`, `c = 2`, `H = W = 3`, `o = 2`, `k = 3`, `S = 1`.

Same padding `(3 - 1) // 2 = 1`, so the output is `(2, 2, 3, 3)`.

```python
import torch as t
import torch.nn.functional as F
x=t.zeros(2,2,3,3)
x[0,0]=t.tensor([[1.,0.,2.],[0.,3.,0.],[1.,0.,1.]])
x[0,1]=t.tensor([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]])
w=t.zeros(2,2,3,3)
w[0,:,1,1]=1.
w[1,0,1]=t.tensor([1.,0.,-1.])
s,p=1,(3-1)//2
oh=1+(x.shape[2]+2*p-w.shape[2])//s
ow=1+(x.shape[3]+2*p-w.shape[3])//s
print(p, (x.shape[0],w.shape[0],oh,ow))
# Hidden checks
assert (x.shape[0],w.shape[0],oh,ow)==(2,2,3,3)
```

Fan-in `2 · 3 · 3 = 18` multiplications per output value; `2 · 18 = 36` weights, `38` with a bias per filter.

```python
print(2*3*3, w.numel(), w.numel()+2)
# Hidden checks
assert w.numel()==36
```

The feature maps. Example `0`'s filter-`0` map is the two channels added; the blank example gives zeros everywhere.

```python
y=F.conv2d(x,w,stride=s,padding=p)
print(y.shape)
print(y[0])
# Hidden checks
assert y.shape==(2,2,3,3) and y[1].abs().sum()==0
assert y[0,1,1].tolist()==[-3.,0.,3.]
```

The upper-left output position is one index pair, `[:, :, 0, 0]`: one value per example and channel.

```python
print(y[:,:,0,0])
# Hidden checks
assert y[:,:,0,0].tolist()==[[1.,0.],[0.,0.]]
```

Mean per example and channel: average over the two spatial axes.

```python
print(y.mean(dim=(2,3)))
# Hidden checks
assert t.allclose(y.mean(dim=(2,3))[0],t.tensor([12/9,-1/9]))
```

Each channel's maximum over every example and position: remove axes `0`, `2` and `3`.

```python
print(y.amax(dim=(0,2,3)))
# Hidden checks
assert y.amax(dim=(0,2,3)).tolist()==[3.,3.]
```

Minimum and maximum of each map, side by side: two `(b, o)` reductions stacked on a new last axis, `(2, 2, 2)`.

```python
mm=t.stack((y.amin(dim=(2,3)),y.amax(dim=(2,3))),
           dim=-1)
print(mm)
# Hidden checks
assert mm[0].tolist()==[[1.,3.],[-3.,3.]]
```

Centred maps: subtract each map's own mean, kept as `(b, o, 1, 1)`.

```python
yc=y-y.mean(dim=(2,3),keepdim=True)
print(yc[0,0])
# Hidden checks
assert t.allclose(yc.sum(dim=(2,3)),t.zeros(2,2),atol=1e-5)
```

Energy: each map's sum of squares, `(b, o)`. Divide by the example's total over channels. The blank example's total is `0`, so divide by `1` there instead and it returns zeros, not `nan`.

```python
e=(y*y).sum(dim=(2,3))
tot=e.sum(dim=1,keepdim=True)
print(e)
print(e/t.where(tot>0,tot,t.ones_like(tot)))
# Hidden checks
share=e/t.where(tot>0,tot,t.ones_like(tot))
assert t.allclose(share[0],t.tensor([20/39,19/39]))
assert share[1].tolist()==[0.,0.]
```

The output is `(2, 2, 3, 3)` from `36` weights; in example `0` filter `0` averages `12/9` and holds `20/39` of the energy, filter `1` the other `19/39`; the blank example gives zeros throughout.

## Faded practice

### q1252
Return the image convolution through the functional library API. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

```python starter
import torch as t
import torch.nn.functional as F

def solve(x,w,s,p):
    pass
```

```python solution
import torch as t
import torch.nn.functional as F

def solve(x,w,s,p):
    return F.conv2d(x,w,stride=s,padding=p)
```

### q1250
Return the image convolution followed by ReLU. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

```python starter
import torch as t
import einops

def solve(x,w,s,p):
    pass
```

```python solution
import torch as t
import einops

def solve(x,w,s,p):
    b,c,h,width=x.shape
    o,_,kh,kw=w.shape
    xx=t.zeros((b,c,h+2*p,width+2*p),dtype=x.dtype)
    xx[:,:,p:p+h,p:p+width]=x
    bs,cs,hs,ws=xx.stride()
    oh=1+(h+2*p-kh)//s
    ow=1+(width+2*p-kw)//s
    win=xx.as_strided((b,c,oh,ow,kh,kw),(bs,cs,s*hs,s*ws,hs,ws))
    y=einops.einsum(win,w,"b c h w i j, o c i j -> b o h w")
    return y.clamp(min=0)
```

## Solo practice

### q405
The output side length from input side, kernel, stride and padding, by integer arithmetic.

### q406
Same formula, returned as a plain int — read the four names in the right order.

### q408
How many multiplications feed ONE output value: channels times kernel area.

### q409
The padding that keeps the size unchanged at stride 1, for an odd kernel.

### q416
Learnable parameter count of a 2-D filter layer, with and without a per-filter offset.

### q1253
Return the output height and width of the image convolution with stride s and padding p, as a tuple of two integers. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1254
Return the mean convolution activation over output positions, per example and output channel, shape (batch,out_channels). x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1256
Return each output channel’s maximum response over all examples and positions, shape (out_channels,). x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1257
Return convolution activation at the upper-left output position, shape (batch,out_channels). Include padding exactly as in the full operation. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1259
Return shape (batch,out_channels,2), containing each response map’s spatial minimum followed by its maximum. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1258
Return convolution feature maps centred to zero spatial mean independently for each example and output channel. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1255
Return the image convolution after shifting each filter by its own mean over (in_channels,kh,kw), so its coefficients sum to zero. Use stride s and padding p. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1260
Return each output channel's energy (sum of squared activations over positions) divided by the example's total energy over all channels, shape (batch,out_channels). Zero-energy examples return zeros. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1261
Return the convolution after subtracting from each window its own mean over input channels and both kernel axes (padding zeros included), shape (batch,out_channels,out_height,out_width). x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

## Integrated practice

### q1262
Return a feature descriptor combining each channel’s mean positive activation and maximum positive activation, shape (batch,2*out_channels), means first. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1263
Return, for each example, the index of the output channel with the largest total activation over all positions, shape (batch,); ties choose first. Use stride s and padding p. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

### q1264
Return the convolution response with every filter divided by its own Euclidean norm (each filter rescaled to unit energy), stride s and padding p. x: float (batch,in_channels,height,width); w: float (out_channels,in_channels,kh,kw); s: stride ≥ 1; p: zero padding on every side. The kernel fits the padded input.

## Misconceptions

- **Stride scales the kernel strides too.** Only the output-position strides are multiplied by `S`; kernel strides stay one image step.
- **A square test image is enough.** It hides a row/column swap; use rectangular images and kernels.
- **`F.conv2d` flips the kernel.** It does not; it is the windowed sum with the weight as given.
- **More output channels means a bigger fan-in.** Fan-in is `in_channels * kh * kw`; output channels only set how many filters exist.
