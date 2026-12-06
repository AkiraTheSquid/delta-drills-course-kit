---
kc: raytracing.batched-segments
title: Every ray against every segment
new_syntax: []
concepts: [pair-axes, judge-then-reduce]
supporting: ['raytracing.segment-intersection', 'torch.broadcasting-rules', 'torch.axis-reductions']
previews: []
faded: [1105, 1106, 1107, 1108, 1729, 1730]
guided: []
independent: [1109, 1110, 1111, 1112, 1113, 1114, 1115, 1116, 1117, 50111]
integrated: [1118, 1119, 1120, 1706, 1707, 1708, 1709]
---

## Concept: Pair axes are independent

With `nr` rays and `ns` segments there are `nr × ns` candidate intersections. The batched computation keeps BOTH axes until every pair has its own verdict: position `[i, j]` of every table means "ray `i` against segment `j`".

The tool is broadcasting with inserted axes. Give rays their own axis and segments theirs: `o[:, None, :]` is `(nr, 1, 2)`, `a[None, :, :]` is `(1, ns, 2)`, and their difference is `(nr, ns, 2)`. The last axis still means coordinates.

```python
import torch as t
o=t.tensor([[0.,0.],[1.,0.]])
a=t.tensor([[2.,1.],[3.,2.],[4.,3.]])
disp=a[None,:,:]-o[:,None,:]
print(disp.shape)
print(disp[1,2])
# Hidden checks
assert disp.shape==(2,3,2) and disp[1,2].tolist()==[3.,3.]
```

The inserted axes are not optional even when the counts happen to match. With `nr == ns`, plain `a - o` pairs ray `i` with segment `i` only, a zip and not a table, and the result looks plausible.

```python
b=t.tensor([[2.,1.],[3.,2.]])
print((b-o).shape, (b[None,:,:]-o[:,None,:]).shape)
# Hidden checks
assert (b-o).shape==(2,2) and (b[None,:,:]-o[:,None,:]).shape==(2,2,2)
```

Rays arrive as `r` of shape `(nr, 2, 3)`, each `[origin, direction]` in 3-D; segments as `s` of shape `(ns, 2, 3)`, each `[start, end]`. One slice both picks the point and inserts the pair axis: `r[:, 0, None, :2]` is the origins as `(nr, 1, 2)`; `s[None, :, 0, :2]` is the starts as `(1, ns, 2)`.

```python
r=t.zeros(4,2,3)
s=t.zeros(5,2,3)
print(r[:,0,None,:2].shape, s[None,:,0,:2].shape)
# Hidden checks
assert r[:,0,None,:2].shape==(4,1,2) and s[None,:,0,:2].shape==(1,5,2)
```

Each pair's matrix has the ray direction and the edge `A − B` as its two columns. `t.stack` needs equal shapes, so first extend each to the full `(nr, ns, 2)`: adding `t.zeros_like` of the other operand broadcasts without changing a value. Stacking on the LAST axis makes the new axis the column index.

```python
d=r[:,1,None,:2]
e=s[None,:,0,:2]-s[None,:,1,:2]
d=d+t.zeros_like(e)
e=e+t.zeros_like(r[:,0,None,:2])
m=t.stack((d,e),dim=-1)
print(d.shape, e.shape, m.shape)
# Hidden checks
assert m.shape==(4,5,2,2)
```

`torch.linalg` treats every leading axis as a batch: `det` of an `(nr, ns, 2, 2)` stack is an `(nr, ns)` table. `solve` takes a matching stack of right-hand sides; writing each as a one-column matrix, `v[..., None]`, and dropping that column afterwards, `[..., 0]`, makes the intent unambiguous.

```python
A=t.eye(2).expand(5,2,2)
rhs=t.ones(5,2)
print(t.linalg.solve(A,rhs[...,None])[...,0].shape)
# Hidden checks
assert t.linalg.solve(A,rhs[...,None])[...,0].shape==(5,2)
```

The validity mask is `(nr, ns)` but the matrices are `(nr, ns, 2, 2)`; to choose matrix by matrix, `valid[..., None, None]` gives the mask two trailing axes of size `1`.

## Worked example: Building every ray-segment system at once

The problem: three rays and three segments in the xy plane. Rays: from `(0, 0)` along `(1, 0)`; from `(0, 1)` along `(1, 1)`; from `(5, 0)` along `(1, 0)`. Segments: `(2, -1)` to `(2, 1)`; `(4, -2)` to `(4, 2)`; `(0, 3)` to `(6, 3)`. For every pair, find the determinant, the ray parameter `u` and segment parameter `v`, and report `u` with `-1` for singular pairs.

The idea: the one-pair system, with a ray axis and a segment axis inserted. Map the givens: `nr = ns = 3`, so every table is `(3, 3)`, and the equal counts make the inserted axes essential.

```python
import torch as t
r=t.tensor([[[0.,0.,0.],[1.,0.,0.]],
            [[0.,1.,0.],[1.,1.,0.]],
            [[5.,0.,0.],[1.,0.,0.]]])
s=t.tensor([[[2.,-1.,0.],[2.,1.,0.]],
            [[4.,-2.,0.],[4.,2.,0.]],
            [[0.,3.,0.],[6.,3.,0.]]])
o=r[:,0,None,:2]
d=r[:,1,None,:2]
a=s[None,:,0,:2]
b=s[None,:,1,:2]
print(o.shape, a.shape)
# Hidden checks
assert o.shape==(3,1,2) and a.shape==(1,3,2)
```

Extend to the pair shape, stack the columns, and take the right-hand side `A − O`.

```python
d=d+t.zeros_like(a)
e=(a-b)+t.zeros_like(o)
m=t.stack((d,e),dim=-1)
v=a-o
print(m.shape, v.shape)
# Hidden checks
assert m.shape==(3,3,2,2) and v.shape==(3,3,2)
```

The determinant table. Column `2` is the horizontal segment: rays `0` and `2` run parallel to it, determinant `0`.

```python
det=t.linalg.det(m)
print(det)
# Hidden checks
assert det.tolist()==[[-2.,-4.,0.],[-2.,-4.,6.],[-2.,-4.,0.]]
```

Validity per pair, then a safe solve: singular matrices become the identity.

```python
valid=det.abs()>=1e-8
safe=t.where(valid[...,None,None],m,t.eye(2))
uv=t.linalg.solve(safe,v[...,None])[...,0]
u,w=uv[...,0],uv[...,1]
print(u)
print(w)
# Hidden checks
assert t.allclose(u,t.tensor([[2.,4.,0.],[2.,4.,2.],[-3.,-1.,-5.]]))
```

The placeholder answers at `[0, 2]` and `[2, 2]` are numbers but mean nothing; report `u` only where valid.

```python
print(t.where(valid,u,-1.))
# Hidden checks
assert t.where(valid,u,-1.).tolist()==[[2.,4.,-1.],[2.,4.,2.],[-3.,-1.,-1.]]
```

Every pair now has its `u` and `v`. Ray `2` meets both vertical lines behind its origin, `u < 0`; the next concept turns these tables into verdicts.

## Faded practice

### q1105
Return displacement from every ray origin to every segment start, shape (nr,ns,2). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o=r[:,0,None,:2]
    a=s[None,:,0,:2]
    v=a-o
    return v
```

### q1106
Return determinants for every pair, shape (nr,ns). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o=r[:,0,None,:2]
    d=r[:,1,None,:2]
    a=s[None,:,0,:2]
    b=s[None,:,1,:2]
    d=d+t.zeros_like(a)
    e=(a-b)+t.zeros_like(o)
    m=t.stack((d,e),dim=-1)
    return t.linalg.det(m)
```

### q1729
Return the edge vector `end − start` of every segment, in the xy plane, as a floating-point PyTorch tensor of shape `(nr, ns, 2)` — position `[i, j]` holds segment `j`'s edge, so the table has a row for every ray even though the edge does not depend on the ray. `r` and `s` are floating-point PyTorch tensors of shapes `(nr, 2, 3)` and `(ns, 2, 3)`, holding `[origin, direction]` per ray and `[start, end]` per segment; coordinates are `(x, y, z)` and `z` is ignored.

```python starter
import torch as t

def solve(r,s):
    """The edge vector of every segment, laid out once per ray: shape (nr, ns, 2)."""
    pass
```

```python solution
import torch as t

def solve(r,s):
    """The edge vector of every segment, laid out once per ray: shape (nr, ns, 2)."""
    o=r[:,0,None,:2]
    a=s[None,:,0,:2]
    b=s[None,:,1,:2]
    return (b-a)+t.zeros_like(o)
```

### q1730
Return, for every ray–segment pair, the 2×2 matrix whose first column is the ray's xy direction and whose second column is the segment's `start − end`, as a floating-point PyTorch tensor of shape `(nr, ns, 2, 2)`: position `[i, j]` is the matrix for ray `i` against segment `j`; within it, rows are the x and y coordinates and the columns are the ray direction and the segment's `start − end`, in that order. `r` and `s` are floating-point PyTorch tensors of shapes `(nr, 2, 3)` and `(ns, 2, 3)`, holding `[origin, direction]` per ray and `[start, end]` per segment; coordinates are `(x, y, z)` and `z` is ignored.

```python starter
import torch as t

def solve(r,s):
    """The required 2x2 matrix for every ray-segment pair."""
    pass
```

```python solution
import torch as t

def solve(r,s):
    """The required 2x2 matrix for every ray-segment pair."""
    o=r[:,0,None,:2]
    d=r[:,1,None,:2]
    a=s[None,:,0,:2]
    b=s[None,:,1,:2]
    d=d+t.zeros_like(a)
    e=(a-b)+t.zeros_like(o)
    return t.stack((d,e),dim=-1)
```

## Concept: Reduce only after judging each pair

Every ingredient of a verdict lives at the pair level: the validity mask, `u ≥ 0`, `v` in `[0, 1]`. Combine them into one `(nr, ns)` Boolean hit table FIRST. A placeholder answer for a singular pair, or a crossing behind the origin, must be ruled out per pair before any reduction sees it.

```python
import torch as t
valid=t.tensor([[True,False],[True,True]])
u=t.tensor([[1.,5.],[-2.,3.]])
w=t.tensor([[.5,.5],[.5,1.5]])
hit=valid&(u>=0)&(w>=0)&(w<=1)
print(hit)
# Hidden checks
assert hit.tolist()==[[True,False],[False,False]]
```

Each question about the scene is then a reduction along one axis, and the axis named is the one that disappears. "Across segments, per ray" is `dim=1`, leaving `(nr,)`; "across rays, per segment" is `dim=0`, leaving `(ns,)`.

```python
hits=t.tensor([[True,False,True],
               [False,False,False]])
print(hits.any(dim=1), hits.sum(dim=1))
print(hits.any(dim=0))
# Hidden checks
assert hits.any(dim=1).tolist()==[True,False]
assert hits.sum(dim=1).tolist()==[2,0]
assert hits.any(dim=0).tolist()==[True,False,True]
```

`any` asks "at least one", `all` asks "every one", `sum` counts, and comparing a count with a number asks "exactly that many". A second reduction answers a question about the whole scene.

```python
print(hits.all(dim=1), hits.sum(dim=1)==1)
print(hits.any(dim=1).all(), hits.sum())
# Hidden checks
assert (hits.sum(dim=1)==1).tolist()==[False,False]
assert not bool(hits.any(dim=1).all())
```

Which rays miss everything: flip "hits anything" with `~` and use it as a mask on the ray numbers.

```python
print(t.arange(2)[~hits.any(dim=1)])
# Hidden checks
assert t.arange(2)[~hits.any(dim=1)].tolist()==[1]
```

## Worked example: Answering scene questions from the hit table

The problem: the scene from the last example. Build the hit table, then answer: how many segments each ray hits; whether every ray hits something; whether each ray hits every segment; which rays miss everything; the total number of hits; how many rays hit at least one segment; which rays hit exactly one; and, per ray, how many lines it crosses behind its origin.

The idea: judge every pair, then reduce. Map the givens: the hit table is `(3, 3)`, rays down the rows.

```python
import torch as t
r=t.tensor([[[0.,0.,0.],[1.,0.,0.]],
            [[0.,1.,0.],[1.,1.,0.]],
            [[5.,0.,0.],[1.,0.,0.]]])
s=t.tensor([[[2.,-1.,0.],[2.,1.,0.]],
            [[4.,-2.,0.],[4.,2.,0.]],
            [[0.,3.,0.],[6.,3.,0.]]])
o=r[:,0,None,:2]
d=r[:,1,None,:2]
a=s[None,:,0,:2]
b=s[None,:,1,:2]
d=d+t.zeros_like(a)
e=(a-b)+t.zeros_like(o)
m=t.stack((d,e),dim=-1)
print(m.shape)
# Hidden checks
assert m.shape==(3,3,2,2)
```

Then the guarded solve from the first segment: mark the singular pairs, swap in the identity there, solve, and split `u` from `v`.

```python
valid=t.linalg.det(m).abs()>=1e-8
safe=t.where(valid[...,None,None],m,t.eye(2))
uv=t.linalg.solve(safe,(a-o)[...,None])[...,0]
u,w=uv[...,0],uv[...,1]
print(valid)
# Hidden checks
assert u.shape==(3,3)
```

Check the shapes before judging. A stack of `(3, 3)` systems, each `2 × 2`, with one right-hand side per system gives one `(u, v)` per pair: `(3, 3, 2)`. The one-column form comes back `(3, 3, 2, 1)` until `[..., 0]` drops the column.

```python
rhs=(a-o)[...,None]
print(safe.shape, rhs.shape)
print(t.linalg.solve(safe,rhs).shape)
print(t.linalg.solve(safe,a-o).shape)
# Hidden checks
assert t.linalg.solve(safe,a-o).shape==(3,3,2)
```

The verdict per pair. Ray `1` meets the first vertical line at `v = 2`, above that segment; ray `2` crosses both vertical lines behind itself.

```python
hit=valid&(u>=0)&(w>=0)&(w<=1)
print(hit)
# Hidden checks
assert hit.tolist()==[[True,True,False],[False,False,True],[False,False,False]]
```

Per ray: hit counts `2, 1, 0`; nobody hits every segment; only ray `1` hits exactly one.

```python
print(hit.sum(dim=1))
print(hit.all(dim=1))
print(hit.sum(dim=1)==1)
# Hidden checks
assert hit.sum(dim=1).tolist()==[2,1,0]
assert (hit.sum(dim=1)==1).tolist()==[False,True,False]
```

Whole scene: not every ray hits something; ray `2` misses everything; `3` hits in total, from `2` rays.

```python
print(hit.any(dim=1).all())
print(t.arange(3)[~hit.any(dim=1)])
print(hit.sum(), hit.any(dim=1).sum())
# Hidden checks
assert t.arange(3)[~hit.any(dim=1)].tolist()==[2]
assert hit.sum().item()==3 and hit.any(dim=1).sum().item()==2
```

Crossings behind the origin are their own verdict, `valid & (u < 0)`, counted per ray. The parallel pair is excluded by `valid` even though its placeholder `u` is negative.

```python
print((valid&(u<0)).sum(dim=1))
# Hidden checks
assert (valid&(u<0)).sum(dim=1).tolist()==[0,0,2]
```

Ray `0` hits both vertical segments, ray `1` only the horizontal one, ray `2` nothing: three hits from two rays.

## Faded practice

### q1107
Return hit verdicts for every pair, shape (nr,ns). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o=r[:,0,None,:2]
    d=r[:,1,None,:2]
    a=s[None,:,0,:2]
    b=s[None,:,1,:2]
    d=d+t.zeros_like(a)
    e=(a-b)+t.zeros_like(o)
    m=t.stack((d,e),dim=-1)
    v=a-o
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(2))
    uv=t.linalg.solve(safe,v[...,None])[...,0]
    u,w=uv[...,0],uv[...,1]
    hit=valid&(u>=0)&(w>=0)&(w<=1)
    return hit
```

### q1108
Return whether each ray hits anything, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o=r[:,0,None,:2]
    d=r[:,1,None,:2]
    a=s[None,:,0,:2]
    b=s[None,:,1,:2]
    d=d+t.zeros_like(a)
    e=(a-b)+t.zeros_like(o)
    m=t.stack((d,e),dim=-1)
    v=a-o
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(2))
    uv=t.linalg.solve(safe,v[...,None])[...,0]
    u,w=uv[...,0],uv[...,1]
    hit=valid&(u>=0)&(w>=0)&(w<=1)
    return hit.any(dim=1)
```

## Solo practice

### q1109
Return the ray parameter u of the supporting-line intersection for every pair, or -1 for a singular pair, shape (nr,ns). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1110
Return how many segments each ray hits, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1111
Return whether every ray hits at least one segment, as a scalar Boolean tensor. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1112
Return whether each ray hits every segment, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1113
Return indices of rays that miss every segment, as a 1-D integer tensor. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1114
Return total number of valid ray–segment intersections, as a scalar integer tensor. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1115
Return number of rays hitting at least one segment, as a scalar integer tensor. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1116
Return whether each ray hits exactly one segment, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1117
Return number of segment pairs whose line intersection is behind the ray origin, per ray, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q50111
A holds one 2-by-2 system per ray: A.shape = (5, 2, 2), b.shape = (5, 2). What shape does t.linalg.solve(A, b) return?

## Integrated practice

### q1118
Return the smallest forward ray parameter among hit segments, or infinity on a miss, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1119
Return counts of rays hitting each segment strictly inside its endpoints, shape (ns,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1120
Return nearest-hit Euclidean travel distances, or infinity for misses, shape (nr,). r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1706
Return the index of the lowest-numbered segment each ray hits, or −1 for a ray that hits nothing, shape (nr,), int64. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1707
Return the nearest hit point of each ray, shape (nr,2), or the ray's own origin where it hits nothing. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1708
Return, for each segment, the index of the ray that hits it with the smallest ray parameter u, or −1 for a segment no ray hits, shape (ns,), int64; ties choose the earlier ray. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1709
Return the fraction of rays that hit at least one segment and the fraction of segments hit by at least one ray, as a (2,) float tensor [rays, segments]. r: rays (nr,2,3) as [origin, direction]; s: segments (ns,2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

## Misconceptions

- **Equal counts let you skip the inserted axes.** Then `a − o` zips ray `i` with segment `i`; the product needs `[:, None]` and `[None, :]`.
- **`stack` broadcasts its inputs.** It requires identical shapes; extending only the direction leaves the edge with an unmatched ray axis — both operands must be `(nr, ns, 2)` first.
- **Reduce as soon as you can.** Every mask is per pair; reduce once, at the end, along the axis the question names.
- **`any(dim=0)` asks about rays.** It removes the ray axis and answers per segment; per-ray questions reduce `dim=1`.
