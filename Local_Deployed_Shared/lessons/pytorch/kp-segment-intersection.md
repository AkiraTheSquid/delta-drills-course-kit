---
kc: raytracing.segment-intersection
title: Ray–segment intersection
new_syntax: ['torch.linalg.det']
concepts: [two-descriptions, membership]
supporting: ['raytracing.ray-parametrisation', 'torch.linalg-basics', 'torch.stack-concat-interleave', 'torch.constructors', 'torch.boolean-masking', 'tensor.row-normalization', 'tensor.indexed-selection']
previews: []
faded: [1089, 1090, 1091, 1092]
guided: []
independent: [1101, 1093, 1094, 1095, 1096, 1098, 1099, 1097, 1100, 50095]
integrated: [1102, 1103, 1104, 1702, 1703, 1704, 1705]
---

## Concept: Two descriptions of one point

A ray is every point `O + u·D` for `u ≥ 0`: an origin plus some multiple of a direction. Each value of `u` names one point along it.

```python
import torch as t
o=t.tensor([0.,0.]); d=t.tensor([1.,0.])
for u in [0.,1.,2.5]:
    print(o+u*d)
# Hidden checks
assert (o+2.5*d).tolist()==[2.5,0.]
```

A segment from `A` to `B` is every point `A + v·(B − A)` for `0 ≤ v ≤ 1`: `v = 0` is `A`, `v = 1` is `B`, `v = 0.5` is the midpoint.

```python
a=t.tensor([3.,-1.]); b=t.tensor([3.,1.])
for v in [0.,.5,1.]:
    print(a+v*(b-a))
# Hidden checks
assert (a+.5*(b-a)).tolist()==[3.,0.]
```

If the ray and the segment meet, one point has both descriptions: `O + u·D = A + v·(B − A)`. Move the unknowns to the left: `u·D + v·(A − B) = A − O`. In the plane that is two equations in two unknowns.

A matrix times a vector `[u, v]` is `u` times the matrix's first column plus `v` times its second. So the matrix for this system has `D` as its first column and `A − B` as its second; `t.stack((d, a - b), dim=1)` places them as columns.

```python
m=t.stack((d,a-b),dim=1)
print(m)
uv=t.tensor([3.,.5])
print(m@uv, 3*d+.5*(a-b))
# Hidden checks
assert m.tolist()==[[1.,0.],[0.,-2.]]
assert t.allclose(m@uv,3*d+.5*(a-b))
```

`t.linalg.solve(m, rhs)` finds the `[u, v]` with `m @ [u, v] = rhs`. The right-hand side is `A − O`, the displacement the two moves must cover together.

```python
uv=t.linalg.solve(m,a-o)
print(uv)
# Hidden checks
assert uv.tolist()==[3.,.5]
```

`u` and `v` say where the two infinite LINES cross. Whether the finite ray and segment meet is the next concept.

## Worked example: Solving for where a ray's line crosses a segment's line

The problem: ray `r = [[1, 1, 0], [1, 1, 0]]` as `[origin, direction]` and segment `s = [[4, 0, 0], [4, 6, 0]]` as `[start, end]`, both in the xy plane. Find the segment's midpoint relative to the ray's origin, then the `(u, v)` where their lines cross, and check it names one point twice.

The idea that applies: two descriptions of one point give a 2×2 system. Map the givens: row `0` of `r` is the origin, row `1` the direction; the third coordinate is `0` and is dropped with `[:2]`.

Unpack the four 2-D points.

```python
import torch as t
r=t.tensor([[1.,1.,0.],[1.,1.,0.]])
s=t.tensor([[4.,0.,0.],[4.,6.,0.]])
o,d=r[0,:2],r[1,:2]
a,b=s[0,:2],s[1,:2]
print(o,d,a,b)
# Hidden checks
assert a.tolist()==[4.,0.] and b.tolist()==[4.,6.]
```

The midpoint is the mean of the two endpoints, down `dim=0`; relative to the origin, subtract `o`.

```python
print(s[:,:2].mean(dim=0)-o)
# Hidden checks
assert (s[:,:2].mean(dim=0)-o).tolist()==[3.,2.]
```

The matrix: `D` in the first column, `A − B` in the second.

```python
m=t.stack((d,a-b),dim=1)
print(m)
# Hidden checks
assert m.tolist()==[[1.,0.],[1.,-6.]]
```

Solve against `A − O`: `u = 3` steps along the direction, `v = 2/3` of the way from `A` to `B`.

```python
uv=t.linalg.solve(m,a-o)
print(uv)
# Hidden checks
assert t.allclose(uv,t.tensor([3.,2/3]))
```

Check: both descriptions give the same point, `(4, 4)`.

```python
u,v=uv[0],uv[1]
print(o+u*d, a+v*(b-a))
# Hidden checks
assert t.allclose(o+u*d,a+v*(b-a))
```

The lines cross at `(4, 4)`, with `u = 3` and `v = 2/3`.

## Faded practice

### q1089
Return the two-column coefficient matrix, shape (2,2). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o,d=r[0,:2],r[1,:2]
    a,b=s[0,:2],s[1,:2]
    m=t.stack((d,a-b),dim=1)
    return m
```

### q1090
Return the displacement from ray origin to first segment endpoint, shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o,d=r[0,:2],r[1,:2]
    a,b=s[0,:2],s[1,:2]
    v=a-o
    return v
```

## Concept: A solution must belong to both objects

The system has one solution only when its two columns point in different directions. If `D` and `A − B` are parallel, or either is zero, the matrix is singular: there is no single crossing. `t.linalg.det(m)` is zero exactly then. Floating-point parallel lines give a determinant NEAR zero, so the test uses a tolerance: `det.abs() >= 1e-8`.

```python
import torch as t
m=t.tensor([[1.,-2.],[0.,0.]])
print(t.linalg.det(m))
print(t.linalg.det(m).abs()>=1e-8)
# Hidden checks
assert float(t.linalg.det(m))==0
```

`solve` raises an error on a singular matrix. The safe pattern swaps in the identity matrix when the pair is invalid, solves, and then never trusts that answer: `t.where(valid, m, t.eye(2))`.

```python
valid=t.linalg.det(m).abs()>=1e-8
safe=t.where(valid,m,t.eye(2))
print(safe)
# Hidden checks
assert safe.tolist()==[[1.,0.],[0.,1.]]
```

A valid crossing is on the RAY only if `u ≥ 0`, and on the SEGMENT only if `0 ≤ v ≤ 1`, endpoints included. A hit needs all of it, combined with `&`. Under these exercises' rules a parallel pair is a miss, even when the lines coincide.

```python
uv=t.tensor([2.,1.2])
u,v=uv[0],uv[1]
print(valid&(u>=0)&(v>=0)&(v<=1))
print((u>=0)&(v>=0)&(v<=1))
# Hidden checks
assert not bool((u>=0)&(v>=0)&(v<=1))
```

An answer that exists only on a hit uses `t.where(hit, value, fallback)`: the value when the test is `True`, the fallback otherwise.

```python
hit=t.tensor(False)
print(t.where(hit,u,-1.))
# Hidden checks
assert t.where(hit,u,-1.).item()==-1.
```

## Worked example: Deciding whether a ray hits a segment and where

The problem: segment from `A = (4, 0)` to `B = (4, 8)`, ray from `O = (0, 2)` with direction `D = (2, 1)`. Decide whether it hits. If it does, report `u`, the hit point and its distance from `A` along the segment. Then repeat with the direction reversed, and with direction `(0, 1)`.

The idea: check the determinant, solve safely, test `u` and `v`, report with `t.where`. Map the givens: the segment is vertical, `A − B = (0, -8)`.

The matrix and its determinant, `2·(-8) − 0·1 = -16`: not zero, so one crossing.

```python
import torch as t
o=t.tensor([0.,2.]); d=t.tensor([2.,1.])
a=t.tensor([4.,0.]); b=t.tensor([4.,8.])
m=t.stack((d,a-b),dim=1)
det=t.linalg.det(m)
print(m)
print(det)
# Hidden checks
assert t.allclose(det,t.tensor(-16.))
```

Solve safely: `u = 2`, `v = 0.5`.

```python
valid=det.abs()>=1e-8
uv=t.linalg.solve(t.where(valid,m,t.eye(2)),a-o)
u,v=uv[0],uv[1]
print(uv)
# Hidden checks
assert t.allclose(uv,t.tensor([2.,.5]))
```

On the ray (`u ≥ 0`) and inside the segment: a hit.

```python
hit=valid&(u>=0)&(v>=0)&(v<=1)
print(hit)
# Hidden checks
assert bool(hit)
```

Reports, each falling back on a miss. The ray parameter is `2`; the point is `O + u·D = (4, 4)`; along the segment it is `v` of the segment's length, `0.5 · 8 = 4` from `A`.

```python
print(t.where(hit,u,-1.))
print(t.where(hit,o+u*d,t.zeros(2)))
print(t.where(hit,v*(b-a).norm(),-1.))
# Hidden checks
assert t.where(hit,o+u*d,t.zeros(2)).tolist()==[4.,4.]
assert t.where(hit,v*(b-a).norm(),-1.).item()==4.
```

Reversed direction `(-2, -1)`: the lines cross at the same point, now with `u = -2`, behind the origin. Not a hit; the "behind" test is `valid & (u < 0)`, and its `u` is reported only when it holds.

```python
d2=-d
m2=t.stack((d2,a-b),dim=1)
v2=t.linalg.det(m2).abs()>=1e-8
uv2=t.linalg.solve(t.where(v2,m2,t.eye(2)),a-o)
print(uv2)
print(v2&(uv2[0]<0))
print(t.where(v2&(uv2[0]<0),uv2[0],0.))
# Hidden checks
assert t.allclose(uv2,t.tensor([-2.,.5]))
```

Direction `(0, 1)` is parallel to the segment: determinant `0`, invalid. The identity stands in so `solve` runs, and `t.where(valid, uv, t.zeros(2))` reports `[0, 0]` in place of its meaningless answer.

```python
d3=t.tensor([0.,1.])
m3=t.stack((d3,a-b),dim=1)
v3=t.linalg.det(m3).abs()>=1e-8
uv3=t.linalg.solve(t.where(v3,m3,t.eye(2)),a-o)
print(v3)
print(t.where(v3,uv3,t.zeros(2)))
# Hidden checks
assert not bool(v3)
assert t.where(v3,uv3,t.zeros(2)).tolist()==[0.,0.]
```

Direction `(2, 1)` hits at `(4, 4)`, `u = 2`, `4` along the segment; reversed, the crossing is behind the origin at `u = -2`; along `(0, 1)`, there is no single crossing.

## Faded practice

### q1091
Return whether the two supporting lines have a unique intersection, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o,d=r[0,:2],r[1,:2]
    a,b=s[0,:2],s[1,:2]
    m=t.stack((d,a-b),dim=1)
    return t.linalg.det(m).abs()>=1e-8
```

### q1092
Return whether ray and segment intersect, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

```python starter
import torch as t

def solve(r,s):
    pass
```

```python solution
import torch as t

def solve(r,s):
    o,d=r[0,:2],r[1,:2]
    a,b=s[0,:2],s[1,:2]
    m=t.stack((d,a-b),dim=1)
    v=a-o
    valid=t.linalg.det(m).abs()>=1e-8
    m=t.where(valid,m,t.eye(2))
    uv=t.linalg.solve(m,v)
    u,w=uv[0],uv[1]
    return valid & (u>=0) & (w>=0) & (w<=1)
```

## Solo practice

### q1101
Return the segment midpoint relative to the ray origin, shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1093
Return the signed determinant of the intersection system, as a scalar tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1094
Return [ray parameter, segment parameter] for unique line intersections; otherwise [0,0], shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1095
Return whether the supporting lines intersect strictly behind the ray origin, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1096
Return whether the supporting lines meet within the segment's extent, whatever the ray's direction, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1098
Return the xy hit point, or [0,0] on a miss, shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1099
Return ray parameter to the supporting-line intersection only when it lies behind the origin; return zero otherwise, as a scalar tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1097
Return the ray parameter u at the hit, or -1 on a miss, as a scalar tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1100
Return distance from the first segment endpoint to the hit point, else -1, as a scalar tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q50095
E1 = t.tensor([2., 1.]), E2 = t.tensor([3., 4.]), T = t.tensor([5., 5.]). What does t.linalg.solve(t.stack([E1, E2], dim=1), T) return?

## Integrated practice

### q1102
Return Euclidean travel distance to a hit, or -1 on a miss, as a scalar float tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1103
Return the interpolation weights of the two segment endpoints at the hit, in endpoint order, or [0,0] on a miss, shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1104
Return whether the ray meets the segment strictly between its endpoints; exclude endpoint hits, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1702
Return the point where the ray meets the segment, shape (2,), or the ray's origin on a miss. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1703
Return which endpoint of the segment the hit is nearer to, as an int64 scalar: 0 for the start, 1 for the end (a hit exactly halfway counts as the start), or −1 on a miss. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss.

### q1704
Return whether the segment is hit going forward along the ray, and whether it would be hit going backward (the direction negated), as a (2,) Boolean tensor [forward, backward]. r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair misses both ways.

### q1705
Return the hit point when the ray meets the segment; otherwise the point of the segment nearest to the ray's origin (an endpoint when the perpendicular foot falls outside the segment), shape (2,). r: ray (2,3) as [origin, direction]; s: segment (2,3) as [start, end]. Float tensors in the xy plane; a singular pair is a miss, and a segment collapsed to one point has that point as its nearest point.

## Misconceptions

- **The columns are `D` and `B − A`.** With `B − A` the sign of `v` flips and the `0 ≤ v ≤ 1` test fails; the second column is `A − B`.
- **A solution means a hit.** It means the infinite lines cross; the ray needs `u ≥ 0` and the segment needs `v` in `[0, 1]`.
- **A singular pair can be skipped by catching the error.** In a batch the error aborts every pair; substitute the identity and mask afterwards.
- **`det == 0` is the right test.** Floating-point parallel lines give a tiny nonzero determinant; compare against a tolerance.
