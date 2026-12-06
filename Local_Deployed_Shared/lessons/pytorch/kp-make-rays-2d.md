---
kc: raytracing.make-rays-2d
title: A 2-D fan of camera rays
new_syntax: []
concepts: [pixel-grid, pixel-direction]
supporting: ['raytracing.make-rays-1d', 'torch.broadcasting-rules', 'torch.reshape-flatten', 'torch.slice-assignment', 'torch.stack-concat-interleave', 'tensor.row-normalization']
previews: []
faded: [1121, 1122, 1123, 1124]
guided: []
independent: [1125, 1132, 1131, 1128, 1127, 1130, 1133, 1126, 1129]
integrated: [1134, 1135, 1136, 1710, 1711, 1712, 1713]
---

## Concept: Pixels form a product of two axes

`make_rays_1d` gave the camera one line of pixels, sampled with a single `linspace`. A real image has two axes: `ny` rows along `y` and `nz` columns along `z`. Later code wants one ray per pixel in a single flat list, so the first job is to list every pixel's `(y, z)` pair, in an order fixed in advance: here `z` changes fastest, so the list walks across one row, then moves to the next `y`.

The procedure has four moves: sample each axis, pair every `y` with every `z`, put the pair side by side, flatten. We follow them on a `2 × 3` image.

Each axis on its own is `t.linspace(-limit, limit, n)`: `n` evenly spaced values with both ends included. With one sample the result is just `-limit`.

```python
import torch as t
y=t.linspace(-3.,3.,2)
z=t.linspace(-1.,1.,3)
print(y)
print(z)
# Hidden checks
assert y.tolist()==[-3.,3.] and z.tolist()==[-1.,0.,1.]
assert _delta_output=="tensor([-3.,  3.])\ntensor([-1.,  0.,  1.])\n"
```

Both `-3` and `3` appear: `linspace` keeps its stop, unlike `arange`.

Next, pair them. Read `y[:,None]+t.zeros_like(z)[None,:]` in three parts. `y[:,None]` is `y` stood up as a column, shape `(2, 1)`. `t.zeros_like(z)[None,:]` is a row of zeros as long as `z`, shape `(1, 3)`. Adding a column to a row broadcasts to `(2, 3)`, and adding zeros changes no value, so every row is one `y` repeated across the image.

```python
yy=y[:,None]+t.zeros_like(z)[None,:]
print(yy)
# Hidden checks
assert yy.tolist()==[[-3.,-3.,-3.],[3.,3.,3.]]
```

The `z` grid is the same move with the roles swapped: a column of zeros as long as `y`, plus `z` as a row. Every row is a copy of `z`.

```python
zz=t.zeros_like(y)[:,None]+z[None,:]
print(zz)
# Hidden checks
assert zz.tolist()==[[-1.,0.,1.],[-1.,0.,1.]]
```

Now `yy[i, j]` and `zz[i, j]` are the two coordinates of the pixel in row `i`, column `j`. Stacking on a new last axis puts them side by side: shape `(2, 3, 2)`, and `grid[1, 2]` is that one pixel's `(y, z)`.

```python
grid=t.stack((yy,zz),dim=-1)
print(grid.shape, grid[1,2])
# Hidden checks
assert grid.shape==(2,3,2) and grid[1,2].tolist()==[3.,1.]
```

Last, `reshape(-1, 2)` reads the `(2, 3)` grid row by row, so `z` changes fastest: exactly the flat order we fixed.

```python
flat=grid.reshape(-1,2)
print(flat)
# Hidden checks
assert flat.tolist()==[[-3.,-1.],[-3.,0.],[-3.,1.],[3.,-1.],[3.,0.],[3.,1.]]
```

Why the order of the two axes matters: the axis you put first in the grid is the one that changes slowest. Swap them and every pixel lands in the wrong place, a transposed image with the right shape. That is also why we test on a `2 × 3` image and not `3 × 3`: the flat count `ny * nz` is the same either way, so only a rectangular image shows the swap.

## Worked example: Building the flat pixel grid

The problem: a camera with `ny = 3` rows along `y` and `nz = 2` columns along `z`, half-widths `yl = 4` and `zl = 1`. List every pixel's `(y, z)` with `z` changing fastest.

The idea that applies is the product of two axes: one `linspace` per axis, broadcast into a grid, stack, flatten. Map the givens onto it: `ny = 3` and `yl = 4` make the `y` axis; `nz = 2` and `zl = 1` make the `z` axis; the answer will have `ny * nz = 6` rows of 2.

Sample `y`: three values from `-4` to `4`.

```python
import torch as t
y=t.linspace(-4.,4.,3)
print(y)
# Hidden checks
assert y.tolist()==[-4.,0.,4.]
```

Sample `z`: two values, so just the two ends.

```python
z=t.linspace(-1.,1.,2)
print(z)
# Hidden checks
assert z.tolist()==[-1.,1.]
```

The `y` grid: `y` as a column plus a row of zeros as long as `z`. Shape `(3, 2)`, each row one `y`.

```python
yy=y[:,None]+t.zeros_like(z)[None,:]
print(yy)
# Hidden checks
assert yy.tolist()==[[-4.,-4.],[0.,0.],[4.,4.]]
```

The `z` grid: a column of zeros as long as `y` plus `z` as a row. Each row is `z`.

```python
zz=t.zeros_like(y)[:,None]+z[None,:]
print(zz)
# Hidden checks
assert zz.tolist()==[[-1.,1.],[-1.,1.],[-1.,1.]]
```

Stack on the last axis, then flatten row by row.

```python
pixels=t.stack((yy,zz),dim=-1).reshape(-1,2)
print(pixels)
# Hidden checks
assert pixels.tolist()==[[-4.,-1.],[-4.,1.],[0.,-1.],[0.,1.],[4.,-1.],[4.,1.]]
```

The result is `(6, 2)`. The first two rows share `y = -4` while `z` runs `-1, 1`: `z` changes fastest, as asked.

## Faded practice

### q1121
Return y pixel coordinates as a vector, shape (ny,). ny: pixels along y; yl: half-width along y. Samples run inclusively from -limit to +limit (a single pixel sits at -limit).

```python starter
import torch as t

def solve(ny,yl):
    return t._____(_____,_____,ny)
```

```python solution
import torch as t

def solve(ny,yl):
    return t.linspace(-yl,yl,ny)
```

### q1122
Return all pixel yz coordinates, shape (ny*nz,2). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

```python starter
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[_____]+t.zeros_like(z)[_____]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    grid=t.stack((yy,zz),dim=_____)
    return grid.reshape(_____)
```

```python solution
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[:,None]+t.zeros_like(z)[None,:]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    grid=t.stack((yy,zz),dim=-1)
    return grid.reshape(-1,2)
```

## Concept: A pixel names a direction through the image plane

The grid gives every pixel a `(y, z)`. To trace a ray through each pixel we need two things per pixel, in the same flat order: where the ray starts, and which way it points.

The camera sits at the point `(0, 0, 0)` and looks along `+x`. In front of it is the image plane, the flat sheet `x = 1`. A pixel with coordinates `(y, z)` on that sheet is the 3-D point `(1, y, z)`: the `x` is always `1`, and `y`, `z` come from the pixel grid.

```python
import torch as t
pixel=t.tensor([1.,-1.,2.])
print(pixel)
# Hidden checks
assert pixel.tolist()==[1.,-1.,2.]
```

A ray needs a direction, and a direction is a difference: where you are going minus where you start, `pixel − origin`. Below, `origin` is a variable holding the camera's position. Here that position is `(0, 0, 0)`, so subtracting it changes nothing and the direction comes out equal to the pixel.

```python
origin=t.zeros(3)
print(origin, pixel-origin)
# Hidden checks
assert origin.tolist()==[0.,0.,0.] and (pixel-origin).tolist()==pixel.tolist()
```

One ray is stored as two rows, `[origin, direction]`, so its shape is `(2, 3)`: row 0 is where the ray starts, row 1 is the way it points.

```python
ray=t.stack((origin,pixel-origin))
print(ray, ray.shape)
# Hidden checks
assert ray.shape==(2,3) and ray[0].tolist()==[0.,0.,0.] and ray[1].tolist()==[1.,-1.,2.]
```

The direction only equals the pixel because the camera is at zero. Move the camera to `(0, 2, 0)` with the plane still at `x = 1`, and the subtraction does real work.

```python
moved=t.tensor([0.,2.,0.])
print(pixel-moved)
# Hidden checks
assert (pixel-moved).tolist()==[1.,-3.,2.]
```

The ray keeps both rows so later code can find any point on it as `origin + u·direction` without knowing where the camera was. At `u = 1` it lands exactly on the pixel, which checks the direction was computed the right way round.

```python
d=pixel-moved
print(moved+1*d, moved+2*d)
# Hidden checks
assert (moved+1*d).tolist()==pixel.tolist() and (moved+2*d).tolist()==[2.,-4.,4.]
```

With the camera back at the origin, the whole fan is one ray per pixel, shape `(ny * nz, 2, 3)`. Start from zeros: every row 0 is already the origin. Index `[:, 1]` picks the direction row of every ray at once, and `[:, 1, k]` picks component `k` of every direction.

```python
rays=t.zeros(6,2,3)
print(rays.shape, rays[:,1])
# Hidden checks
assert rays.shape==(6,2,3) and rays.eq(0).all()
```

Every pixel sits on the plane `x = 1`, so component `0` of every direction is `1`.

```python
rays[:,1,0]=1
print(rays[:,1])
# Hidden checks
assert rays[:,1,0].eq(1).all() and rays[:,1,1:].eq(0).all()
```

Components `1` and `2` are the pixel's `y` and `z`, flattened with `reshape(-1)` into one value per pixel in the same `z`-fastest order as the rays.

## Worked example: Filling the direction row of every ray

The problem: the same camera as before (`ny = 3`, `nz = 2`, `yl = 4`, `zl = 1`), at the origin, looking through the plane `x = 1`. Build every ray, shape `(ny * nz, 2, 3)`.

The idea that applies: a ray is `[origin, pixel − origin]`, and with the origin at zero the direction is the pixel `(1, y, z)`. Map the givens: `ny * nz = 6` rays; row 0 of each stays zero; component 0 of each direction is `1` (the plane); components 1 and 2 come from the flattened `y` and `z` grids.

The pixel grids, built as in the first example.

```python
import torch as t
y=t.linspace(-4.,4.,3)
z=t.linspace(-1.,1.,2)
yy=y[:,None]+t.zeros_like(z)[None,:]
zz=t.zeros_like(y)[:,None]+z[None,:]
print(yy.reshape(-1), zz.reshape(-1))
# Hidden checks
assert yy.reshape(-1).tolist()==[-4.,-4.,0.,0.,4.,4.] and zz.reshape(-1).tolist()==[-1.,1.,-1.,1.,-1.,1.]
```

Six rays of zeros. Every origin row is now done.

```python
rays=t.zeros(6,2,3)
print(rays.shape)
# Hidden checks
assert rays.shape==(6,2,3) and rays.eq(0).all()
```

Component 0 of every direction: the plane is `x = 1`.

```python
rays[:,1,0]=1
print(rays[:,1,0])
# Hidden checks
assert rays[:,1,0].tolist()==[1.]*6
```

Components 1 and 2: one flattened grid each.

```python
rays[:,1,1]=yy.reshape(-1)
rays[:,1,2]=zz.reshape(-1)
print(rays[:,1])
# Hidden checks
assert rays[:,1].tolist()==[[1.,-4.,-1.],[1.,-4.,1.],[1.,0.,-1.],[1.,0.,1.],[1.,4.,-1.],[1.,4.,1.]]
```

Check one ray. Flat index 4 is row 2, column 0 of the image: `y = 4`, `z = -1`. Its ray starts at the origin and points at `(1, 4, -1)`.

```python
print(rays[4])
# Hidden checks
assert rays[4].tolist()==[[0.,0.,0.],[1.,4.,-1.]]
```

The answer is `rays`, shape `(6, 2, 3)`.

## Faded practice

### q1123
Return camera rays from the origin through plane x=1, shape (ny*nz,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

```python starter
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[:,None]+t.zeros_like(z)[None,:]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    r=t.zeros(_____,2,3)
    r[_____]=1
    r[:,1,1]=yy.reshape(-1)
    r[_____]=_____
    return r
```

```python solution
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[:,None]+t.zeros_like(z)[None,:]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    r=t.zeros(ny*nz,2,3)
    r[:,1,0]=1
    r[:,1,1]=yy.reshape(-1)
    r[:,1,2]=zz.reshape(-1)
    return r
```

### q1124
The camera sits at the origin and looks through the image plane x=1. Return each ray's direction only, shape (ny*nz,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

```python starter
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[:,None]+t.zeros_like(z)[None,:]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    r=t.zeros(ny*nz,2,3)
    r[_____]=1
    r[_____]=yy.reshape(-1)
    r[_____]=zz.reshape(-1)
    return _____
```

```python solution
import torch as t

def solve(ny,nz,yl,zl):
    y=t.linspace(-yl,yl,ny)
    z=t.linspace(-zl,zl,nz)
    yy=y[:,None]+t.zeros_like(z)[None,:]
    zz=t.zeros_like(y)[:,None]+z[None,:]
    r=t.zeros(ny*nz,2,3)
    r[:,1,0]=1
    r[:,1,1]=yy.reshape(-1)
    r[:,1,2]=zz.reshape(-1)
    return r[:,1]
```

## Solo practice

### q1125
Return the yz coordinates as an image grid, shape (ny,nz,2): entry [i, j] is the (y, z) of the pixel in row i, column j. ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit).

### q1132
Return the yz coordinates of the final pixel in each y-row, shape (ny,2). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1131
Return each pixel's squared distance from the image centre (y = 0, z = 0), as a flat vector of shape (ny*nz,) in image order. ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1128
Camera rays start at the origin and pass through the pixel (1, y, z) on the plane x=1. Return only the rays through the first z-column of the image (the first pixel of every y-row), shape (ny,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1127
Camera rays start at the origin and pass through the pixel (1, y, z) on the plane x=1. Return the point each ray reaches at parameter u=2 (origin plus 2 times direction), shape (ny*nz,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1130
Return directions through plane x=2 using the same yz pixel coordinates, shape (ny*nz,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1133
Return directions from camera (0,0,1) to pixels on fixed plane x=1, shape (ny*nz,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1126
Camera rays start at the origin and pass through the pixel (1, y, z) on the plane x=1. Return only the rays through pixels with nonnegative y, shape (k,2,3), in image order. ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1129
Return rays from camera (0,1,0) through the fixed plane x=1, shape (ny*nz,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

## Integrated practice

### q1134
A renderer that compares distances along rays wants every direction scaled to length 1. Return rays from the origin with unit-length directions through plane x=1, shape (ny*nz,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1135
The sensor is mounted mirrored, so each row of the picture comes out reversed. Return rays from the origin through plane x=1 with the image reversed along z within each y row, shape (ny*nz,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1136
A second camera is mounted at (-1,1,0) and looks at the same plane. Return its rays through the fixed plane x=1 with unit-length directions, shape (ny*nz,2,3). ny: pixels along y; nz: pixels along z; yl: half-width along y; zl: half-width along z. Each axis is sampled inclusively from -limit to +limit (a single pixel sits at -limit); flatten with z changing fastest.

### q1710
To aim the camera, find the pixel that looks most nearly straight ahead. Return the flat pixel index whose camera ray (from the origin through the plane x=1) points closest to the +x axis, i.e. has the largest cosine with (1,0,0), as an int64 scalar; ties choose the earlier pixel. ny, nz: pixels along y and z; yl, zl: half-widths along y and z. Each axis is sampled at equally spaced points from −limit to +limit inclusive (a single pixel sits at −limit), and z changes fastest in the flat order.

### q1711
A longer lens moves the image plane further from the camera. Return camera rays from the origin through the image plane x=f with UNIT-LENGTH directions, shape (ny*nz,2,3): each direction is the pixel point (f, y, z) scaled to length 1. ny, nz: pixels along y and z; yl, zl: half-widths along y and z; f: the plane's distance along x, positive. Each axis is sampled at equally spaced points from −limit to +limit inclusive (a single pixel sits at −limit), and z changes fastest in the flat order.

### q1712
A line scanner has a vertical bar of cameras instead of one point. Return its rays, shape (ny*nz,2,3): the ray for pixel (y, z) starts at origin (0, y, 0) and has direction (1, 0, z). ny, nz: pixels along y and z; yl, zl: half-widths along y and z. Each axis is sampled at equally spaced points from −limit to +limit inclusive (a single pixel sits at −limit), and z changes fastest in the flat order.

### q1713
To draw a frame around the picture, list its edge pixels. Return the flat indices of the pixels on the image border — any pixel in the first or last row, or in the first or last column — in increasing flat order, shape (2·ny + 2·nz − 4,), int64. ny: pixels along y (rows); nz: pixels along z (columns), both ≥ 2; z changes fastest in the flat order.

## Misconceptions

- **The flat order does not matter.** It decides which pixel each ray is; `z` fastest means `y` is the outer axis of the grid.
- **`linspace` excludes the endpoint like `arange`.** It includes both ends, and one sample sits at the lower limit.
- **Direction equals the pixel point.** Only for a camera at the origin; in general it is pixel minus origin.
- **A square test grid is sufficient.** It hides a swapped axis order; use `ny ≠ nz`.
