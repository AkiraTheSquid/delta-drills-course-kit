---
kc: raytracing.triangle-intersection
title: Ray–triangle intersection
new_syntax: []
concepts: [barycentric, three-unknowns]
supporting: ['raytracing.segment-intersection', 'torch.linalg-basics', 'torch.broadcasting-rules']
previews: []
faded: [1137, 1138, 1139, 1140]
guided: []
independent: [1141, 1142, 1143, 1144, 1145, 1146, 1147, 1148, 1149]
integrated: [1150, 1151, 1152, 1714, 1715, 1716, 1717]
---

## Concept: A triangle is spanned by two edge vectors

Starting at vertex `A`, the edge vectors `B − A` and `C − A` span the triangle's plane: every point of the plane is `A + u·(B − A) + v·(C − A)` for some pair `(u, v)`.

```python
import torch as t
a=t.tensor([2.,0.,0.])
b=t.tensor([2.,4.,0.])
c=t.tensor([2.,0.,4.])
p=a+.25*(b-a)+.5*(c-a)
print(p)
# Hidden checks
assert p.tolist()==[2.,1.,2.]
```

Regrouped, the same point is a weighted sum of the three vertices: `(1 − u − v)·A + u·B + v·C`. The three weights add to `1`; they are the point's barycentric coordinates, and `t.stack((1 - u - v, u, v))` collects them.

```python
u,v=t.tensor(.25),t.tensor(.5)
w=t.stack((1-u-v,u,v))
print(w)
print(w[0]*a+w[1]*b+w[2]*c)
# Hidden checks
assert t.allclose(w[0]*a+w[1]*b+w[2]*c,p)
```

The point is inside the triangle exactly when all three weights are at least `0`: `u ≥ 0`, `v ≥ 0` and `u + v ≤ 1`. Edges and vertices count as inside. The sum test matters: `u ≤ 1` and `v ≤ 1` alone describe the PARALLELOGRAM `A, B, C, B + C − A`, twice the triangle.

```python
uv=t.tensor([[.2,.3],[.8,.7],[0.,1.]])
print((uv>=0).all(dim=1)&(uv.sum(dim=1)<=1))
print((uv>=0).all(dim=1)&(uv<=1).all(dim=1))
# Hidden checks
assert ((uv>=0).all(dim=1)&(uv.sum(dim=1)<=1)).tolist()==[True,False,True]
```

Strictly inside, edges excluded, swaps every `≥` for `>` and `≤` for `<`. The edge opposite `A`, from `B` to `C`, is where `u + v = 1`; floats rarely hit it exactly, so test `(u + v - 1).abs() < 1e-6`.

The centroid is the point with all three weights `1/3`: the mean of the vertices, `tr.mean(dim=0)` when the vertices are the rows of `tr`.

```python
tr=t.stack((a,b,c))
print(tr.mean(dim=0))
# Hidden checks
assert t.allclose(tr.mean(dim=0),(a+b+c)/3)
```

## Worked example: Locating points of a triangle by their coordinates

The problem: the triangle `A = (0, 0, 1)`, `B = (4, 0, 1)`, `C = (0, 4, 1)`, and four coordinate pairs `(0.25, 0.25)`, `(0.5, 0.5)`, `(0.75, 0.5)`, `(0, 0)`. Find each point and its three weights, then decide which points are inside, strictly inside, and on edge `BC`. Finally find the centroid relative to the point `(1, 1, -1)`.

The idea that applies: point from the two edge vectors; inside means all three weights at least `0`. Map the givens: the triangle lies in the plane `z = 1`; four pairs, so each test returns `(4,)`.

```python
import torch as t
tr=t.tensor([[0.,0.,1.],[4.,0.,1.],[0.,4.,1.]])
a,b,c=tr
uv=t.tensor([[.25,.25],[.5,.5],[.75,.5],[0.,0.]])
u,v=uv[:,0],uv[:,1]
pts=a+u[:,None]*(b-a)+v[:,None]*(c-a)
print(pts)
# Hidden checks
assert pts.tolist()==[[1.,1.,1.],[2.,2.,1.],[3.,2.,1.],[0.,0.,1.]]
```

The weights for `A`, `B`, `C`, one row per point. The third point's weight on `A` is negative.

```python
w=t.stack((1-u-v,u,v),dim=1)
print(w)
# Hidden checks
assert t.allclose(w[2],t.tensor([-.25,.75,.5]))
```

Inside: all weights at least `0`. Strictly inside: all above `0`. Only the first point is strictly inside; the second is on an edge and the fourth is vertex `A`.

```python
print((w>=0).all(dim=1))
print((w>0).all(dim=1))
# Hidden checks
assert (w>=0).all(dim=1).tolist()==[True,True,False,True]
assert (w>0).all(dim=1).tolist()==[True,False,False,False]
```

On edge `BC`: `u + v` within `1e-6` of `1`. That alone tests the edge's whole LINE, so combine it with the inside test to keep only the edge itself. Only the second point qualifies.

```python
on_bc=(u+v-1).abs()<1e-6
print(on_bc)
print(on_bc&(w>=0).all(dim=1))
# Hidden checks
assert (on_bc&(w>=0).all(dim=1)).tolist()==[False,True,False,False]
```

The centroid, relative to `(1, 1, -1)`.

```python
print(tr.mean(dim=0)-t.tensor([1.,1.,-1.]))
# Hidden checks
assert t.allclose(tr.mean(dim=0)-t.tensor([1.,1.,-1.]),t.tensor([1/3,1/3,2.]))
```

The first, second and fourth points are inside, only the first strictly; the second is on edge `BC`; the third is outside, past that edge.

## Faded practice

### q1137
Return edge vectors B−A and C−A as columns, shape (3,2). tr: triangle (3,3), vertices A,B,C.

```python starter
import torch as t

def solve(tr):
    pass
```

```python solution
import torch as t

def solve(tr):
    return t.stack((tr[1]-tr[0],tr[2]-tr[0]),dim=1)
```

### q1138
Return the ray/triangle coefficient matrix, shape (3,3). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o,d=r
    a,b,c=tr
    m=t.stack((-d,b-a,c-a),dim=1)
    return m
```

## Concept: Match a ray point to a triangle point

A ray point is `O + s·D`; a triangle point is `A + u·(B − A) + v·(C − A)`. Set them equal and move the unknowns left: `−s·D + u·(B − A) + v·(C − A) = O − A`. That is three equations in three unknowns, with matrix columns `−D`, `B − A`, `C − A` and right-hand side `O − A`.

The first column is `−D` because `s·D` moved across the equals sign. Use `D` instead and `s` comes out negated: every hit in front looks like it is behind.

```python
import torch as t
o=t.tensor([0.,0.,0.]); d=t.tensor([1.,0.,0.])
a=t.tensor([3.,-1.,-1.])
b=t.tensor([3.,1.,-1.])
c=t.tensor([3.,-1.,1.])
m=t.stack((-d,b-a,c-a),dim=1)
print(m)
# Hidden checks
assert m.tolist()==[[-1.,0.,0.],[0.,2.,0.],[0.,0.,2.]]
```

The solution `(s, u, v)` reads as: travel `s` along the ray, landing at triangle coordinates `(u, v)`.

```python
suv=t.linalg.solve(m,o-a)
print(suv)
# Hidden checks
assert suv.tolist()==[3.,.5,.5]
```

A ray parallel to the triangle's plane, or a flat triangle, makes the matrix singular. As with segments: test `det(m).abs() >= 1e-8`, solve with the `3 × 3` identity in its place, and count the pair as a miss.

```python
flat=t.stack((-t.tensor([0.,1.,0.]),b-a,c-a),dim=1)
print(t.linalg.det(flat))
# Hidden checks
assert float(t.linalg.det(flat))==0
```

A hit needs the ray part and the triangle part: `s ≥ 0` (in front of the origin), and `(u, v)` inside. Dropping `s ≥ 0` asks whether the ray's whole LINE meets the triangle; adding `s ≤ 1` asks whether it meets it within one direction length.

## Worked example: Deciding a ray-triangle hit and reporting it

The problem: the triangle `tr` from the last example, `A = (0, 0, 1)`, `B = (4, 0, 1)`, `C = (0, 4, 1)`, and the ray `r` from `(1, 1, -1)` along `(0, 0, 1)`. Decide whether the ray hits; report `s` or `-1`, the hit point, its vertex weights and its distance from `A`. Test the variants: within one direction length, line only, strictly inside, on edge `BC`. Then reverse the ray.

The idea: build and safely solve the 3×3 system, then test `s` and `(u, v)`. Map the givens: `r` is `[origin, direction]`, `tr` is `[A, B, C]`; both unpack by rows.

```python
import torch as t
r=t.tensor([[1.,1.,-1.],[0.,0.,1.]])
tr=t.tensor([[0.,0.,1.],[4.,0.,1.],[0.,4.,1.]])
o,d=r
a,b,c=tr
m=t.stack((-d,b-a,c-a),dim=1)
valid=t.linalg.det(m).abs()>=1e-8
print(m)
print(valid)
# Hidden checks
assert bool(valid)
```

Solve safely: `s = 2` direction lengths to the plane `z = 1`, landing at `(u, v) = (0.25, 0.25)`.

```python
suv=t.linalg.solve(t.where(valid,m,t.eye(3)),o-a)
s,u,v=suv
print(suv)
# Hidden checks
assert t.allclose(suv,t.tensor([2.,.25,.25]))
```

The verdict and its variants. In front and inside: a hit. Within one direction length: no, `s = 2`. Strictly inside: yes. On edge `BC`: no.

```python
hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
print(hit)
print(hit&(s<=1))
print(valid&(s>=0)&(u>0)&(v>0)&(u+v<1))
print(hit&((u+v-1).abs()<1e-6))
# Hidden checks
assert bool(hit) and not bool(hit&(s<=1))
```

Reports, each with its fallback for a miss. The ray parameter is `2`; the point is `O + s·D = (1, 1, 1)`; the weights are `(0.5, 0.25, 0.25)`; the distance from `A` is `√2`.

```python
p=o+s*d
print(t.where(hit,s,-1.))
print(t.where(hit,p,t.zeros(3)))
print(t.where(hit,t.stack((1-u-v,u,v)),t.zeros(3)))
print(t.where(hit,(p-a).norm(),-1.))
# Hidden checks
assert t.where(hit,p,t.zeros(3)).tolist()==[1.,1.,1.]
assert t.allclose(t.where(hit,(p-a).norm(),-1.),t.tensor(2**.5))
```

Reversed, along `(0, 0, -1)`: the line still crosses the triangle at the same point, now `s = -2`. The line test passes; the ray test fails.

```python
d2=-d
m2=t.stack((-d2,b-a,c-a),dim=1)
s2,u2,v2=t.linalg.solve(m2,o-a)
line=(u2>=0)&(v2>=0)&(u2+v2<=1)
print(s2)
print(line, line&(s2>=0))
# Hidden checks
assert t.allclose(s2,t.tensor(-2.)) and bool(line) and not bool(line&(s2>=0))
```

The ray hits at `(1, 1, 1)` with `s = 2` and weights `(0.5, 0.25, 0.25)`; reversed, only its line meets the triangle.

## Faded practice

### q1139
Return whether the ray intersects the triangle, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o,d=r
    a,b,c=tr
    m=t.stack((-d,b-a,c-a),dim=1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid,m,t.eye(3))
    suv=t.linalg.solve(safe,o-a)
    s,u,v=suv
    hit=valid&(s>=0)&(u>=0)&(v>=0)&(u+v<=1)
    return hit
```

### q1140
Return [s,u,v] for nonsingular plane intersections, else [0,0,0], shape (3,). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

```python starter
import torch as t

def solve(r,tr):
    pass
```

```python solution
import torch as t

def solve(r,tr):
    o,d=r
    a,b,c=tr
    m=t.stack((-d,b-a,c-a),dim=1)
    valid=t.linalg.det(m).abs()>=1e-8
    safe=t.where(valid,m,t.eye(3))
    suv=t.linalg.solve(safe,o-a)
    return t.where(valid,suv,t.zeros(3))
```

## Solo practice

### q1141
Return whether the ray hits the triangle within one direction length (travel parameter s at most one), as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1142
Return whether the supporting line of the ray meets the triangle, with no forward-ray condition, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1143
Return hit position in world coordinates, or zero vector on a miss, shape (3,). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1144
Return vertex weights [A,B,C] for a hit, or zero vector on a miss, shape (3,). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1145
Return forward travel parameter to a hit, else -1, as a scalar tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1146
Return whether the ray hits strictly inside the triangle, excluding edges, as a scalar Boolean tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1147
Return the distance between the hit point and first vertex, or -1 on a miss, as a scalar tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1148
Return whether the ray hits the edge opposite A, including its endpoints, as a scalar Boolean tensor; use absolute tolerance 1e-6 for the edge. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1149
Return the centroid of the triangle relative to the ray origin, shape (3,). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

## Integrated practice

### q1150
Return Euclidean travel distance to a hit, else -1, as a scalar tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1151
Return interpolated vertex value at a hit when A,B,C carry values 2,5,11; return -1 on a miss, as a scalar tensor. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1152
Return the displacement from the triangle centroid to a hit, else zero, shape (3,). r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1714
Return the colour seen along the ray: the triangle's per-vertex colours blended by the hit's barycentric weights [wA, wB, wC] (the weights with hit = wA·A + wB·B + wC·C and wA + wB + wC = 1), shape (3,), or zeros on a miss. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C; col: colours (3,3), one RGB row per vertex in the same order. Parallel or degenerate pairs are misses.

### q1715
Return the Euclidean distance from the hit point to the nearest of the three vertices, as a scalar tensor, or −1 on a miss. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs are misses.

### q1716
Return the travel parameter s (the point is origin + s·direction) at which the ray hits the triangle and at which it hits the parallelogram with corners A, B, C and B+C−A, as a (2,) tensor [triangle, parallelogram], with −1 for each miss. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C. Parallel or degenerate pairs miss both.

### q1717
Return the travel parameter s (the point is origin + s·direction) at which the ray's line crosses the triangle's plane and whether that crossing is a hit, as a (2,) tensor [s, hit] with hit written as 1. or 0.; return [−1, 0] when the pair is singular (ray parallel to the plane). A crossing behind the origin is not a hit. r: ray (2,3) as [origin, direction]; tr: triangle (3,3), vertices A,B,C.

## Misconceptions

- **`u ≤ 1` and `v ≤ 1` bound the triangle.** They bound the parallelogram; `u + v ≤ 1` is the third edge.
- **The first column is `D`.** It is `−D`; otherwise `s` flips sign and forward hits fail `s ≥ 0`.
- **A solvable system is a hit.** The plane was hit; the point must also satisfy `s ≥ 0` and the barycentric bounds.
- **Points on an edge are outside.** Bounds are inclusive; an edge point has one weight zero and still counts.
