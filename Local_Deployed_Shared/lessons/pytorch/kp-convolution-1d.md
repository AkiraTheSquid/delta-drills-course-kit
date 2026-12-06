---
kc: cnn.convolution-1d
title: 1-D convolution from strided windows
new_syntax: []
concepts: [windows, stride-padding]
supporting: ['cnn.stride-views', 'einops.einsum', 'torch.slice-assignment', 'torch.constructors', 'torch.sorting', 'torch.transpose-axes', 'tensor.row-normalization', 'torch.stack-concat-interleave', 'python.control-flow']
previews: []
faded: [1233, 1234, 1235, 1236]
guided: []
independent: [1237, 1238, 1239, 1240, 1241, 1242, 1243, 1244, 1245]
integrated: [1246, 1247, 1248]
---

## Concept: One filter, many windows

A convolution scores every local patch of a signal with the same small filter. For a signal of width `W` and a kernel of length `K` there are `W - K + 1` valid windows, every run of `K` consecutive values, and output `p` is the dot product of window `p` with the filter.

The windows come from a view, not a copy. `x.as_strided((W-K+1, K), (stride, stride))` makes a `(positions, kernel)` table whose row `p` starts `p` values in: stepping to the next window and stepping to the next value inside a window are both one storage step, so both strides are equal.

```python
import torch as t
x=t.tensor([1.,2.,4.,8.])
windows=x.as_strided((3,2),(1,1))
print(windows)
# Hidden checks
assert windows.tolist()==[[1.,2.],[2.,4.],[4.,8.]]
```

Multiply each row by the filter and sum along the kernel axis. The first weight meets the first value of each window; PyTorch's convolution does not flip the filter.

```python
w=t.tensor([1.,-1.])
print((windows*w).sum(dim=1))
# Hidden checks
assert (windows*w).sum(dim=1).tolist()==[-1.,-2.,-4.]
```

With channels and a batch, input `x` is `(batch, in_channels, width)` and the filter bank `w` is `(out_channels, in_channels, kernel)`. The window view gains the two leading axes, `(batch, in_channels, positions, kernel)`, with strides taken from `x.stride()`: the batch and channel strides as they are, the position and kernel strides both equal to the width stride.

```python
x=t.arange(12.).reshape(2,2,3)
bs,cs,ws=x.stride()
win=x.as_strided((2,2,2,2),(bs,cs,ws,ws))
print(x.stride())
print(win[1,0])
# Hidden checks
assert win[1,0].tolist()==[[6.,7.],[7.,8.]]
```

Each output filter reads every input channel, so the einsum sums over channel `c` AND kernel `k`, keeping batch, output channel and position: `"b c p k, o c k -> b o p"`. Leaving a letter out of the output sums over that axis too: `"-> b p"` adds the filters' responses, `"-> o p"` adds over the batch.

After the convolution, ordinary tensor tools apply: `clamp(min=0)` keeps the positive part, and `max(dim=2)` takes each filter's strongest response over positions.

## Worked example: Convolving a batch with a filter bank

The problem: one example with two channels, `[1, 2, 0, 3]` and `[2, 0, 1, 1]`, and two filters of kernel `2`: filter `0` takes channel `0`'s first value plus channel `1`'s second; filter `1` is `[1, -1]` on both channels. Compute the valid convolution, its positive part, each filter's maximum, the responses summed over filters, and the convolution with each filter centred across channels.

The idea that applies: window view, then one einsum. Map the givens: `b = 1`, `c = 2`, `W = 4`, `o = 2`, `K = 2`, so `W - K + 1 = 3` positions and the output is `(1, 2, 3)`.

```python
import torch as t
import einops
x=t.tensor([[[1.,2.,0.,3.],[2.,0.,1.,1.]]])
w=t.tensor([[[1.,0.],[0.,1.]],
            [[1.,-1.],[1.,-1.]]])
b,c,width=x.shape
o,_,k=w.shape
n=width-k+1
print(n)
# Hidden checks
assert n==3
```

The window view, `(1, 2, 3, 2)`, strides from `x`.

```python
st=x.stride()
win=x.as_strided((b,c,n,k),(st[0],st[1],st[2],st[2]))
print(win[0,0])
print(win[0,1])
# Hidden checks
assert win[0,0].tolist()==[[1.,2.],[2.,0.],[0.,3.]]
```

One einsum. Position `0` of filter `0` is `1 + 0 = 1`; position `2` of filter `1` is `(0 - 3) + (1 - 1) = -3`.

```python
y=einops.einsum(win,w,"b c p k, o c k -> b o p")
print(y)
# Hidden checks
assert y.tolist()==[[[1.,3.,1.],[1.,1.,-3.]]]
```

The positive part, then each filter's maximum over positions, shape `(1, 2)`.

```python
print(y.clamp(min=0))
print(y.max(dim=2)[0])
# Hidden checks
assert y.max(dim=2)[0].tolist()==[[3.,1.]]
```

Summed over the filters: drop `o` from the output.

```python
print(einops.einsum(win,w,"b c p k, o c k -> b p"))
# Hidden checks
assert einops.einsum(win,w,"b c p k, o c k -> b p").tolist()==[[2.,4.,-2.]]
```

Centring each filter across input channels subtracts, at each kernel position, the mean over the channel axis `dim=1`. Filter `1` is the same on both channels, so it centres to all zeros.

```python
wc=w-w.mean(dim=1,keepdim=True)
print(wc)
print(einops.einsum(win,wc,"b c p k, o c k -> b o p"))
# Hidden checks
assert wc[1].abs().sum().item()==0
```

Filter `0` responds `1, 3, 1` and peaks at `3`; filter `1` responds `1, 1, -3` and peaks at `1`.

## Faded practice

### q1233
Return valid convolution with stride one and no padding. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

```python starter
import torch as t
import einops

def solve(x,w):
    pass
```

```python solution
import torch as t
import einops

def solve(x,w):
    b,c,width=x.shape
    o,_,k=w.shape
    win=x.as_strided((b,c,width-k+1,k),(x.stride(0),x.stride(1),x.stride(2),x.stride(2)))
    y=einops.einsum(win,w,"b c p k, o c k -> b o p")
    return y
```

### q1234
Return each filter’s valid output averaged over positions. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

```python starter
import torch as t
import einops

def solve(x,w):
    pass
```

```python solution
import torch as t
import einops

def solve(x,w):
    b,c,width=x.shape
    o,_,k=w.shape
    win=x.as_strided((b,c,width-k+1,k),(x.stride(0),x.stride(1),x.stride(2),x.stride(2)))
    y=einops.einsum(win,w,"b c p k, o c k -> b o p")
    return y.mean(dim=2)
```

## Concept: Stride chooses positions; padding extends the signal

Two knobs change which windows exist. A stride `S` makes consecutive windows start `S` values apart: the view's position stride becomes `S` times the width stride, while the kernel stride stays the same.

```python
import torch as t
x=t.tensor([1.,2.,3.,4.,5.])
print(x.as_strided((2,3),(2,1)))
# Hidden checks
assert x.as_strided((2,3),(2,1)).tolist()==[[1.,2.,3.],[3.,4.,5.]]
```

Stride-`S` outputs are every `S`-th stride-1 output, so without padding `y[:, :, ::S]` of the full convolution gives the same numbers.

Padding `P` adds `P` zeros at each end before any window is taken, so windows can sit on the edges. A view cannot reach storage that does not exist, so padding is a real tensor: allocate zeros of the padded width, write `x` into the middle with a slice assignment, and take strides from the PADDED tensor.

```python
padded=t.zeros(5)
padded[1:4]=t.tensor([1.,2.,3.])
print(padded)
# Hidden checks
assert padded.tolist()==[0.,1.,2.,3.,0.]
```

Zero is the right padding for a weighted sum: zero times any weight adds nothing.

With both knobs, the number of windows is the number of window starts that fit: `1 + (W + 2P - K) // S`.

```python
W,P,K,S=3,1,3,2
print(1+(W+2*P-K)//S)
# Hidden checks
assert 1+(W+2*P-K)//S==2
```

Reductions over the output `(batch, out_channels, positions)` name the axes they remove: `mean(dim=(0, 2))` averages each filter over batch and positions, leaving `(out_channels,)`. `t.argsort(scores, descending=True)` lists the filters from highest score to lowest.

## Worked example: Convolving with stride and padding, then ranking the filters

The problem: two examples of one channel, `[3, 1, 2, 4]` and `[1, 0, 2, 1]`; two filters of kernel `3`, `[1, 1, 1]` and `[1, 0, -1]`; stride `2`, padding `1`. Find the output width, the padded signal, the convolution, each filter's mean response, the filters ranked by mean squared response, and the response summed over the batch.

The idea: pad, take strided windows from the padded tensor, one einsum, then reduce. Map the givens: `b = 2`, `c = 1`, `W = 4`, `o = 2`, `K = 3`, `S = 2`, `P = 1`.

The output width: `1 + (4 + 2 - 3) // 2 = 2`.

```python
import torch as t
import einops
x=t.tensor([[[3.,1.,2.,4.]],[[1.,0.,2.,1.]]])
w=t.tensor([[[1.,1.,1.]],[[1.,0.,-1.]]])
s,p=2,1
b,c,width=x.shape
o,_,k=w.shape
print(1+(width+2*p-k)//s)
# Hidden checks
assert 1+(width+2*p-k)//s==2
```

The padded signal: zeros of width `4 + 2`, with `x` written into positions `1` to `4`.

```python
xx=t.zeros((b,c,width+2*p))
xx[:,:,p:p+width]=x
print(xx)
# Hidden checks
assert xx[0,0].tolist()==[0.,3.,1.,2.,4.,0.]
```

Windows from the padded tensor's strides; the position stride is `s` times the width stride. The windows of example `0` start at padded positions `0` and `2`.

```python
step=xx.stride()
n=1+(xx.shape[2]-k)//s
win=xx.as_strided((b,c,n,k),
                  (step[0],step[1],s*step[2],step[2]))
print(win[0,0])
# Hidden checks
assert win[0,0].tolist()==[[0.,3.,1.],[1.,2.,4.]]
```

The convolution, `(2, 2, 2)`.

```python
y=einops.einsum(win,w,"b c p k, o c k -> b o p")
print(y)
# Hidden checks
assert y.tolist()==[[[4.,7.],[-1.,-3.]],[[1.,3.],[0.,-1.]]]
```

Each filter's mean over batch and positions, then its mean square, and the filters ranked by it.

```python
print(y.mean(dim=(0,2)))
score=(y*y).mean(dim=(0,2))
print(score)
print(t.argsort(score,descending=True))
# Hidden checks
assert y.mean(dim=(0,2)).tolist()==[3.75,-1.25]
assert t.argsort(score,descending=True).tolist()==[0,1]
```

Summed over the batch: drop `b` from the einsum output.

```python
print(einops.einsum(win,w,"b c p k, o c k -> o p"))
# Hidden checks
assert einops.einsum(win,w,"b c p k, o c k -> o p").tolist()==[[5.,10.],[-1.,-4.]]
```

Centring a filter bank across input channels changes only `w`: at each kernel position, subtract that position's mean over the in-channel axis, `dim=1` with `keepdim=True`. One channel would centre to all zeros, so take a two-channel example, `x2` of shape `(1, 2, 4)` and one filter `w2` of shape `(1, 2, 3)`. The channel means per kernel position are `[2, 1, 1]`.

```python
x2=t.tensor([[[1.,2.,0.,3.],[2.,2.,1.,1.]]])
w2=t.tensor([[[1.,0.,2.],[3.,2.,0.]]])
print(w2.mean(dim=1,keepdim=True))
wc=w2-w2.mean(dim=1,keepdim=True)
print(wc)
# Hidden checks
assert wc.tolist()==[[[-1.,-1.,1.],[1.,1.,-1.]]]
```

Then the same pad, strided windows and einsum, with the centred filter: `(1, 1, 2)`.

```python
xx2=t.zeros((1,2,4+2*p))
xx2[:,:,p:p+4]=x2
st2=xx2.stride()
win2=xx2.as_strided((1,2,n,k),
                    (st2[0],st2[1],s*st2[2],st2[2]))
y2=einops.einsum(win2,wc,"b c p k, o c k -> b o p")
print(y2)
# Hidden checks
assert y2.tolist()==[[[1.,3.]]]
```

Without padding, stride-2 outputs are every second stride-1 output.

```python
st=x.stride()
full=x.as_strided((b,c,width-k+1,k),
                  (st[0],st[1],st[2],st[2]))
yf=einops.einsum(full,w,"b c p k, o c k -> b o p")
print(yf)
print(yf[:,:,::2])
# Hidden checks
assert yf[:,:,::2].tolist()==[[[6.],[1.]],[[3.],[-1.]]]
```

With padding the output is `(2, 2, 2)`; filter `0` averages `3.75` and ranks first.

## Faded practice

### q1235
Return x with p zeros added at both ends of its width axis, preserving batch and channels. x: float (batch,in_channels,width); p: zeros added at each end.

```python starter
import torch as t

def solve(x,p):
    pass
```

```python solution
import torch as t

def solve(x,p):
    b,c,width=x.shape
    y=t.zeros((b,c,width+2*p),dtype=x.dtype)
    y[:,:,p:p+width]=x
    return y
```

### q1236
Return convolution with stride s and symmetric zero padding p. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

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
    b,c,width=x.shape
    o,_,k=w.shape
    xx=t.zeros((b,c,width+2*p),dtype=x.dtype)
    xx[:,:,p:p+width]=x
    step=xx.stride()
    n=1+(xx.shape[2]-k)//s
    win=xx.as_strided((b,c,n,k),(step[0],step[1],s*step[2],step[2]))
    y=einops.einsum(win,w,"b c p k, o c k -> b o p")
    return y
```

## Solo practice

### q1237
Return the valid convolution (stride one, no padding) summed over output channels, shape (batch,out_width). x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

### q1238
Return the valid convolution (stride one, no padding) with every negative value replaced by 0, shape (batch,out_channels,out_width). x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

### q1239
Return each filter's largest valid-convolution output (stride one, no padding) over positions, shape (batch,out_channels). x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

### q1240
Return the convolution with stride s and no padding, shape (batch,out_channels,out_width). x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel). s: stride ≥ 1. The kernel fits the input.

### q1241
Return the output width of the convolution with stride s and padding p, as an integer. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

### q1242
Centre each filter across input channels (subtract, at each kernel position, its mean over the in_channels axis), then return the convolution with stride s and padding p, shape (batch,out_channels,out_width). x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel). s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

### q1243
Return each filter’s activation averaged across both batch and positions, using stride s and padding p. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

### q1244
Return the convolution response summed over the batch, shape (out_channels,out_width), with stride s and padding p. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

### q1245
Return filters ranked by descending mean squared activation over batch and positions. Use stride s and padding p; scores are distinct. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

## Integrated practice

### q1246
Return concatenated valid convolution responses at stride one and stride two, with no padding: first all stride-one positions, then stride-two positions. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel).

### q1247
Return nonnegative convolution features scaled to total one per example; all-zero features stay zero. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

### q1248
Return responses with local input means removed before scoring each filter window. Use stride s and zero padding p; mean includes padding and averages channels and kernel positions. x: float (batch,in_channels,width); w: float (out_channels,in_channels,kernel); s: stride ≥ 1; p: zeros added at each end. The kernel fits the padded input.

## Misconceptions

- **The filter is reversed before multiplying.** Not in PyTorch; weight `0` meets the first value of each window.
- **Each output channel reads one input channel.** It reads all of them; the sum runs over channel and kernel axes together.
- **Padding is a view.** Padding allocates a new tensor; strides must be read from that tensor, not from `x`.
- **Stride `S` skips values inside a window.** It skips window *starts*; each window still holds `K` consecutive values.
