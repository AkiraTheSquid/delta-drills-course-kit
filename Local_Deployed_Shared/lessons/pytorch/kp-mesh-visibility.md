---
kc: raytracing.mesh-visibility
title: Nearest hit in a mesh
new_syntax: []
concepts: [nearest-hit, depth-vs-distance]
supporting: ['raytracing.triangle-intersection', 'raytracing.batched-segments', 'raytracing.make-rays-2d', 'tensor.indexed-selection', 'torch.dtype-astype']
previews: []
faded: [1153, 1154, 1155, 1156]
guided: []
independent: [1157, 1158, 1159, 1160, 1161, 1162, 1163, 1164, 1165, 50098]
integrated: [1166, 1167, 1168, 1718, 1719, 1720, 1721, 50102]
---

## Concept: Visibility chooses the nearest of many hits

A ray through a mesh can cross several triangles; the one you SEE is the nearest: the valid, forward hit with the smallest travel `s`. The batched pipeline keeps one `s` and one verdict per ray-triangle pair, shape `(nr, nt)`, and reduces over the triangle axis last.

Misses must not win the minimum. Replace their `s` with infinity first, `t.where(hit, s, inf)`: no finite depth loses to `inf`, and a row with no hits reports `inf`, meaning background.

```python
import torch as t
inf=float("inf")
s=t.tensor([[5.,2.,1.],[3.,4.,2.]])
hit=t.tensor([[True,True,False],[False,False,False]])
depth=t.where(hit,s,inf)
print(depth)
print(depth.min(dim=1)[0])
# Hidden checks
assert depth.min(dim=1)[0].tolist()==[2.,inf]
```

Ray `0`'s `s = 1` belongs to a miss and is ignored. The `s ≥ 0` test matters as much as the triangle test: drop it and a surface BEHIND the camera, with negative `s`, beats every real one.

```python
s2=t.tensor([[2.,-3.,5.]])
ok=t.tensor([[True,True,True]])
print(t.where(ok,s2,inf).min(dim=1)[0])
# Hidden checks
assert t.where(ok,s2,inf).min(dim=1)[0].item()==-3.
```

`min(dim=1)` returns the values and their positions. A position is returned even for an all-`inf` row, so "which triangle" needs a background check: `t.where(value < inf, index, -1)`.

```python
value,index=depth.min(dim=1)
print(value, index)
print(t.where(value<inf,index,-1))
# Hidden checks
assert t.where(value<inf,index,-1).tolist()==[1,-1]
```

The FARTHEST hit uses the opposite filler: `-1` cannot win a maximum against any `s ≥ 0`, and stays as the answer for a miss.

```python
print(t.where(hit,s,-1.).max(dim=1)[0])
# Hidden checks
assert t.where(hit,s,-1.).max(dim=1)[0].tolist()==[5.,-1.]
```

An average over the rays that see something is a mask on the nearest depths. If no ray sees anything the mask is empty and the mean is `nan`, so `t.where(seen.any(), …, 0.)` supplies the fallback.

```python
seen=value<inf
print(t.where(seen.any(),value[seen].mean(),0.))
# Hidden checks
assert t.where(seen.any(),value[seen].mean(),0.).item()==2.
```

## Worked example: Finding the triangle each ray sees

The problem: two triangles, `T0` in the plane `z = 2` with corners `(0, 0)`, `(4, 0)`, `(0, 4)`, and `T1` in the plane `z = 4` with corners `(0, 0)`, `(8, 0)`, `(0, 8)`. Three rays: from `(1, 1, 0)` along `(0, 0, 1)`; from `(4, 4, 0)` along `(0, 0, 2)`; from `(1, 1, 0)` along `(0, 0, -1)`. Find the hit table and its counts, then the nearest depth, the visible triangle, the farthest hit, and the mean nearest depth over rays that see something.

The idea: the triangle system with a ray axis and a triangle axis, judge every pair, reduce last. Map the givens: `nr = 3`, `nt = 2`, every table is `(3, 2)`; the matrices are `(3, 2, 3, 3)`.

```python
import torch as t
r=t.tensor([[[1.,1.,0.],[0.,0.,1.]],
            [[4.,4.,0.],[0.,0.,2.]],
            [[1.,1.,0.],[0.,0.,-1.]]])
tr=t.tensor([[[0.,0.,2.],[4.,0.,2.],[0.,4.,2.]],
             [[0.,0.,4.],[8.,0.,4.],[0.,8.,4.]]])
o=r[:,None,0,:]
d=r[:,None,1,:]
a=tr[None,:,0,:]
b=tr[None,:,1,:]
c=tr[None,:,2,:]
m=t.stack((-d+t.zeros_like(a),b-a+t.zeros_like(o),
           c-a+t.zeros_like(o)),dim=-1)
print(m.shape)
# Hidden checks
assert m.shape==(3,2,3,3)
```

Safe solve, then the three tables `s`, `u`, `v`.

```python
valid=t.linalg.det(m).abs()>=1e-8
safe=t.where(valid[...,None,None],m,t.eye(3))
suv=t.linalg.solve(safe,(o-a)[...,None])[...,0]
s,u,v=suv[...,0],suv[...,1],suv[...,2]
print(s)
# Hidden checks
assert s.tolist()==[[2.,4.],[1.,2.],[-2.,-4.]]
```

The hit table. Ray `1` passes outside `T0` (`u = v = 1`) and lands on `T1`'s long edge; ray `2` points away from both.

```python
hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
print(hit)
# Hidden checks
assert hit.tolist()==[[True,True],[False,True],[False,False]]
```

Counts from the hit table: hits per ray, more than one, the background rays, the fraction of rays that see something, the triangle crossed by the most rays, and the hits strictly inside an edge (ray `1`'s edge hit is excluded).

```python
print(hit.sum(dim=1), hit.sum(dim=1)>1)
print(t.arange(3)[~hit.any(dim=1)])
print(hit.any(dim=1).to(t.float32).mean())
print(hit.sum(dim=0).argmax())
print((hit&(u>0)&(v>0)&(u+v<1)).sum())
# Hidden checks
assert hit.sum(dim=1).tolist()==[2,1,0]
assert hit.sum(dim=0).argmax().item()==1
assert (hit&(u>0)&(v>0)&(u+v<1)).sum().item()==2
```

Depth with `inf` for misses, then the nearest value and the visible triangle.

```python
inf=float("inf")
depth=t.where(hit,s,inf)
value,index=depth.min(dim=1)
print(value)
print(t.where(value<inf,index,-1))
# Hidden checks
assert value.tolist()==[2.,2.,inf]
assert t.where(value<inf,index,-1).tolist()==[0,1,-1]
```

The farthest hit per ray, and the mean nearest depth over the two rays that see a surface.

```python
print(t.where(hit,s,-1.).max(dim=1)[0])
seen=value<inf
print(t.where(seen.any(),value[seen].mean(),0.))
# Hidden checks
assert t.where(hit,s,-1.).max(dim=1)[0].tolist()==[4.,2.,-1.]
```

Ray `0` sees `T0` at `s = 2`, ray `1` sees `T1` at `s = 2`, ray `2` sees background. Had the `s ≥ 0` test been dropped, ray `2` would report a "nearest" surface at `s = -4`.

## Faded practice

### q1153
Return hit verdicts for all pairs, shape (nr,nt). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o=r[:,None,0,:]
    d=r[:,None,1,:]
    a=tr[None,:,0,:]
    b=tr[None,:,1,:]
    c=tr[None,:,2,:]
    m=t.stack((-d+t.zeros_like(a),b-a+t.zeros_like(o),c-a+t.zeros_like(o)),dim=-1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(3))
    suv=t.linalg.solve(safe,(o-a)[...,None])[...,0]
    s,u,v=suv[...,0],suv[...,1],suv[...,2]
    hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
    return hit
```

### q1154
Return travel parameters for valid hits and infinity for misses, shape (nr,nt). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o=r[:,None,0,:]
    d=r[:,None,1,:]
    a=tr[None,:,0,:]
    b=tr[None,:,1,:]
    c=tr[None,:,2,:]
    m=t.stack((-d+t.zeros_like(a),b-a+t.zeros_like(o),c-a+t.zeros_like(o)),dim=-1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(3))
    suv=t.linalg.solve(safe,(o-a)[...,None])[...,0]
    s,u,v=suv[...,0],suv[...,1],suv[...,2]
    hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
    depth=t.where(hit,s,t.tensor(float("inf")))
    return depth
```

## Concept: Depth and physical distance are different

Once a ray has its nearest `s`, two questions follow: WHERE is the hit, and HOW FAR away is it? Both come from `O + s·D`, and the second has a trap.

The hit point is the ray formula evaluated at that `s`: start at `O`, walk `s` copies of `D`.

```python
import torch as t
o=t.tensor([0.,0.,0.])
d=t.tensor([1.,2.,2.])
s=t.tensor(4.)
print(o+s*d)
# Hidden checks
assert (o+s*d).tolist()==[4.,8.,8.]
```

The trap: `s` counts DIRECTION-LENGTHS, not distance. Each step of `s` moves `|D|` units, so the distance from `O` to the hit is `s · |D|`. Here `|D| = 3`, so `s = 4` is `12` units away, not `4`.

```python
print(d.norm())
print(s*d.norm(), (s*d).norm())
# Hidden checks
assert float(d.norm())==3. and float(s*d.norm())==12.
```

`s` and distance agree only when `|D| = 1`. Camera rays with `Dx = 1` are NOT unit vectors once they tilt, so `s` there is depth along `x`, not distance.

Why the nearest-hit choice is still safe: within ONE ray every candidate shares the same `|D|`, so ordering by `s` and ordering by distance agree. ACROSS rays they can disagree: two rays both at `s = 2` with `|D| = 1` and `|D| = 2` are `2` and `4` units away.

```python
s=t.tensor([2.,2.])
dirs=t.tensor([[0.,0.,1.],[0.,0.,2.]])
print(s*dirs.norm(dim=1))
# Hidden checks
assert (s*dirs.norm(dim=1)).tolist()==[2.,4.]
```

So: choose the visible triangle with `s`, per ray; convert to a point or a distance only after that choice, when there is one `s` per ray.

## Worked example: Converting a hit's travel parameter to a point and a distance

We recover the hit point and the physical distance for a ray whose direction is not a unit vector. `|D| = 3`, so the distance is three times the travel parameter.

```python
import torch as t
o=t.tensor([1.,0.,0.]); d=t.tensor([1.,2.,2.]); s=4.
point=o+s*d
print(point)
# Hidden checks
assert point.tolist()==[5.,8.,8.]
```

The distance from the origin to that point, computed directly, agrees with `s * |D|`: the same `12`, arrived at two ways.

```python
print((point-o).norm(), s*d.norm())
# Hidden checks
assert float((point-o).norm())==12. and float(s*d.norm())==12.
```

Across rays the units differ. In the last example rays `0` and `1` both saw a surface at `s = 2`, but their directions have lengths `1` and `2`: the physical distances are `2` and `4`. Each ray's own `s` times its own `|D|`.

```python
s=t.tensor([2.,2.])
dirs=t.tensor([[0.,0.,1.],[0.,0.,2.]])
print(dirs.norm(dim=1))
print(s*dirs.norm(dim=1))
# Hidden checks
assert (s*dirs.norm(dim=1)).tolist()==[2.,4.]
```

## Faded practice

### q1155
Return nearest valid travel parameter per ray, or infinity, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o=r[:,None,0,:]
    d=r[:,None,1,:]
    a=tr[None,:,0,:]
    b=tr[None,:,1,:]
    c=tr[None,:,2,:]
    m=t.stack((-d+t.zeros_like(a),b-a+t.zeros_like(o),c-a+t.zeros_like(o)),dim=-1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(3))
    suv=t.linalg.solve(safe,(o-a)[...,None])[...,0]
    s,u,v=suv[...,0],suv[...,1],suv[...,2]
    hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
    depth=t.where(hit,s,t.tensor(float("inf")))
    return depth.min(dim=1)[0]
```

### q1156
Return whether each ray has any visible surface, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o=r[:,None,0,:]
    d=r[:,None,1,:]
    a=tr[None,:,0,:]
    b=tr[None,:,1,:]
    c=tr[None,:,2,:]
    m=t.stack((-d+t.zeros_like(a),b-a+t.zeros_like(o),c-a+t.zeros_like(o)),dim=-1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid[...,None,None],m,t.eye(3))
    suv=t.linalg.solve(safe,(o-a)[...,None])[...,0]
    s,u,v=suv[...,0],suv[...,1],suv[...,2]
    hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
    return hit.any(dim=1)
```

## Solo practice

### q1157
Return number of triangles hit by each ray, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1158
Return the mean of the nearest travel parameters over the rays that see a surface, as a scalar tensor; return zero when no ray does. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1159
Return index of nearest triangle, or -1 on background, shape (nr,); ties choose first. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1160
Return the index of the triangle crossed by the most rays, counting every valid intersection, as a scalar integer tensor; ties choose first. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1161
Return indices of background rays, as a 1-D integer tensor. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1162
Return number of valid pair intersections strictly inside triangle edges, as a scalar integer tensor. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1163
Return fraction of rays seeing at least one triangle, as a scalar float tensor. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1164
Return whether each ray crosses more than one triangle, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1165
Return the farthest valid travel parameter per ray, or -1 on a miss, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q50098
A kernel forgets the s ≥ 0 check: nearest = t.where(valid, s, t.inf).min() with s = t.tensor([2., -3., 5.]) and valid all True. What value does nearest hold?

## Integrated practice

### q1166
Return nearest hit positions in world coordinates, or zero vectors for background, shape (nr,3). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1167
Return nearest-hit Euclidean distance for each ray, or infinity for background, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1168
Return how many pixels show each triangle as the nearest surface, shape (nt,), excluding background; ties choose first. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1718
Return whether each triangle is visible — the NEAREST hit of at least one ray, not merely hit by one; equal depths choose the smaller triangle index — shape (nt,), Boolean. r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1719
Return, per ray, the depth gap between its nearest and second-nearest hit (second s minus nearest s, where the hit point is origin + s·direction), or infinity where the ray has fewer than two hits, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q1720
Return the depth image restricted to the KEPT triangles: per ray, the smallest s among hits on triangles flagged True (the hit point is origin + s·direction), or infinity if none, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C; keep: Boolean (nt,). Singular pairs and hits behind the origin are misses.

### q1721
Return a shaded image: per ray, 1/(1 + distance) where distance is the physical Euclidean distance from the origin to the nearest hit (directions need not be unit length), and 0 for background, shape (nr,). r: rays (nr,2,3) as [origin, direction]; tr: triangles (nt,3,3), vertices A,B,C. Singular pairs and hits behind the origin are misses.

### q50102
Three rays by two triangles: s = t.tensor([[2., 5.], [-1., 3.], [1., 4.]]), valid = t.tensor([[True, True], [True, True], [False, True]]). What is t.where(valid & (s >= 0), s, t.inf).min(dim=1).values?

## Misconceptions

- **Misses can be filled with zero.** Zero wins every minimum; a miss must be `inf`.
- **`argmin` of an all-`inf` row is background.** It is a valid-looking index; check the minimum value first.
- **`s` is a distance.** It is a multiple of `D`; distance is `s * |D|`, equal only for unit directions.
- **Reduce over triangles before checking `s ≥ 0`.** A hit behind the camera would then be the nearest; mask per pair, then reduce.
