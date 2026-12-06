---
kc: tensor.row-normalization
title: Row lengths and unit rows
new_syntax: ['Tensor.norm', 'Tensor.norm#dim', 'Tensor.norm#keepdim', 'torch.where']
concepts: [row-length, unit-rows]
supporting: ['torch.axis-reductions', 'torch.broadcasting-rules', 'torch.boolean-masking', 'torch.argmin-argmax', 'torch.constructors']
previews: []
faded: [993, 994, 995, 996]
guided: []
independent: [997, 999, 1000, 1002, 1073, 50085, 1001, 1071, 1072, 998]
integrated: [1003, 1004, 1005, 1682, 1683, 1684, 1685]
---

## Concept: Length belongs to a vector

A row of a matrix is a vector: its entries are coordinates, and together they fix both a direction and a length. Most uses want the two apart: compare directions while ignoring how long the vectors are, or rescale every row to a chosen length. So the first job is the length on its own.

The length is the Euclidean norm, built in three moves: square every coordinate, add the squares along the row, take the square root. Squaring first is what makes length ignore sign: a step of `-3` is as long as a step of `3`.

```python
import torch as t
x=t.tensor([[6.,8.],[0.,3.]])
print(x*x)
# Hidden checks
assert (x*x).tolist()==[[36.,64.],[0.,9.]]
```

Adding along `dim=1` consumes the coordinate axis and leaves one squared length per row. The rule for any reduction applies: the axis you name is the one that disappears.

```python
print((x*x).sum(dim=1))
# Hidden checks
assert (x*x).sum(dim=1).tolist()==[100.,9.]
```

The square root turns squared lengths into lengths: `10` for the row `6, 8`, and `3` for `0, 3`.

```python
print(t.sqrt((x*x).sum(dim=1)))
# Hidden checks
assert t.sqrt((x*x).sum(dim=1)).tolist()==[10.,3.]
```

`x.norm(dim=1)` does all three moves in one call, for every row at once: shape `(m,)`, one number per row.

```python
print(x.norm(dim=1))
# Hidden checks
assert x.norm(dim=1).tolist()==[10.,3.]
```

ARENA often writes the same call as a function, `t.linalg.norm(x, dim=1)`. It is the same norm with the tensor passed in as the first argument, and it gives the same lengths.

```python
print(t.linalg.norm(x,dim=1))
# Hidden checks
assert t.linalg.norm(x,dim=1).tolist()==[10.,3.]
```

Passing `keepdim=True` keeps the reduced axis as size one, so the result is `(m, 1)` instead of `(m,)`. That column shape is the one that broadcasts back against the rows, which the next segment relies on.

```python
print(x.norm(dim=1,keepdim=True))
# Hidden checks
assert x.norm(dim=1,keepdim=True).tolist()==[[10.],[3.]]
```

## Worked example: Measuring the length of every row

The problem: `x` has the rows `5, 12` and `8, 15`. Find each row's squared length and its length, one number per row, then the lengths again as an `(m, 1)` column.

The idea that applies is the norm: square, add along the row, square root. Map the givens: `m = 2` rows, each with `n = 2` coordinates, and the coordinates run along `dim=1`, so that is the axis to reduce. One number per row is a flat `(m,)` result; the column comes from `keepdim=True`.

Square every coordinate.

```python
import torch as t
x=t.tensor([[5.,12.],[8.,15.]])
print(x*x)
# Hidden checks
assert (x*x).tolist()==[[25.,144.],[64.,225.]]
```

Add along the row: the squared lengths, `25 + 144` and `64 + 225`, one per row.

```python
sq=(x*x).sum(dim=1)
print(sq)
# Hidden checks
assert sq.tolist()==[169.,289.]
```

Square root: the lengths.

```python
print(t.sqrt(sq))
# Hidden checks
assert t.sqrt(sq).tolist()==[13.,17.]
```

The same lengths in one call, first flat, then with `keepdim=True` as an `(m, 1)` column. Any reduction takes `keepdim`: the last line sums the raw coordinates of each row into a column.

```python
print(x.norm(dim=1))
print(x.norm(dim=1,keepdim=True))
print(x.sum(dim=1,keepdim=True))
# Hidden checks
assert x.norm(dim=1,keepdim=True).tolist()==[[13.],[17.]] and x.norm(dim=1).tolist()==[13.,17.]
assert x.sum(dim=1,keepdim=True).tolist()==[[17.],[23.]]
```

Once the lengths are a vector, earlier tools apply to them. Which row is longest? `argmax` over the lengths gives its index: row `1`, length `17`.

```python
print(x.norm(dim=1).argmax())
# Hidden checks
assert x.norm(dim=1).argmax().item()==1
```

Comparing every row's length with every other row's is broadcasting from an earlier lesson: the lengths as a column against the lengths as a row give an `(m, m)` table, entry `[i, j]` = length `i` / length `j`.

```python
n=x.norm(dim=1)
print(n[:,None]/n[None,:])
# Hidden checks
assert t.allclose(n[:,None]/n[None,:],t.tensor([[1.,13/17],[17/13,1.]]))
```

The rows have lengths `13` and `17`; their squared lengths are `169` and `289`; the longest is row `1`, `17/13` times as long as row `0`.

## Faded practice

### q993
Return row lengths, shape (m,). x: float (m,n), every row nonzero.

```python starter
import torch as t

def solve(x):
    return x._____(_____=_____)
```

```python solution
import torch as t

def solve(x):
    return x.norm(dim=1)
```

### q994
Return squared row lengths, shape (m, 1). x: float (m,n), every row nonzero.

```python starter
import torch as t

def solve(x):
    return (_____).sum(_____=_____,_____=_____)
```

```python solution
import torch as t

def solve(x):
    return (x*x).sum(dim=1,keepdim=True)
```

## Concept: Change length, preserve direction

The lengths from the first segment let us split a row into its length and its direction. Dividing a nonzero vector by its own length gives a unit vector: same direction, length exactly one.

```python
import torch as t
v=t.tensor([6.,8.])
print(v/v.norm())
# Hidden checks
assert t.allclose(v/v.norm(),t.tensor([.6,.8]))
```

Direction is preserved because every coordinate is divided by the same number. For a whole matrix, each row must be divided by its OWN length, so the lengths have to be the `(m, 1)` column: it broadcasts across each row.

```python
x=t.tensor([[6.,8.],[0.,3.]])
unit=x/x.norm(dim=1,keepdim=True)
print(unit)
# Hidden checks
assert t.allclose(unit,t.tensor([[.6,.8],[0.,1.]]))
```

Without `keepdim` the lengths are `(m,)`, and broadcasting lines a flat vector up with the last axis, the COLUMNS. On this `2 × 3` matrix that is a shape clash; on a square matrix it silently divides the wrong entries.

```python
x3=t.tensor([[1.,2.,2.],[0.,0.,4.]])
print(x3.norm(dim=1).shape)
print(x3.norm(dim=1,keepdim=True).shape)
# Hidden checks
assert x3.norm(dim=1).shape==(2,) and x3.norm(dim=1,keepdim=True).shape==(2,1)
```

A unit row times a number has that number as its length, so "rescale every row to length `L`" is "normalize, then multiply by `L`".

```python
print((3*unit).norm(dim=1))
# Hidden checks
assert t.allclose((3*unit).norm(dim=1),t.tensor([3.,3.]))
```

A zero row has no direction, and dividing it by its length divides by zero. When a task says zero rows must be kept, replace the zero lengths before dividing. `t.where(condition, a, b)` picks `a` where the condition holds and `b` elsewhere, so `t.where(n==0, t.ones_like(n), n)` turns each zero length into `1` and leaves the rest alone; the zero row is then divided by one and stays zero.

```python
z=t.tensor([[0.,0.],[0.,-7.]])
n=z.norm(dim=1,keepdim=True)
print(z/t.where(n==0,t.ones_like(n),n))
# Hidden checks
assert (z/t.where(n==0,t.ones_like(n),n)).tolist()==[[0.,0.],[0.,-1.]]
```

## Worked example: Rescaling every row to a chosen length

The problem: `x` has the rows `0, -7` and `6, 8`. Rescale every row to length `2`, keeping its direction.

The idea that applies: divide each row by its own length to get a unit row, then multiply by the target length. Map the givens: `m = 2` rows, target `L = 2`, coordinates along `dim=1`; neither row is zero, so no `where` is needed.

The lengths, as a column so they divide row by row.

```python
import torch as t
x=t.tensor([[0.,-7.],[6.,8.]])
n=x.norm(dim=1,keepdim=True)
print(n)
# Hidden checks
assert n.tolist()==[[7.],[10.]]
```

Divide: unit rows. Their lengths are all one.

```python
unit=x/n
print(unit)
print(unit.norm(dim=1))
# Hidden checks
assert t.allclose(unit,t.tensor([[0.,-1.],[.6,.8]])) and t.allclose(unit.norm(dim=1),t.ones(2))
```

Multiply by the target length.

```python
scaled=2*unit
print(scaled)
print(scaled.norm(dim=1))
# Hidden checks
assert t.allclose(scaled,t.tensor([[0.,-2.],[1.2,1.6]])) and t.allclose(scaled.norm(dim=1),t.tensor([2.,2.]))
```

The answer is `scaled`: same directions as `x`, every row of length `2`.

The divide-by-its-own-length move works on any vector you build first. Two builds come up often. Adding the rows (`sum(dim=0)`) gives ONE vector, and a single vector is divided by its plain `.norm()`: here `[1, 2] + [2, 2] = [3, 4]`, length `5`.

```python
y=t.tensor([[1.,2.],[2.,2.]])
v=y.sum(dim=0)
print(v/v.norm())
# Hidden checks
assert t.allclose(v/v.norm(),t.tensor([.6,.8]))
```

Slicing keeps the rows, so the result is still a matrix and still needs the `(m, 1)` column of lengths. Keeping coordinates 1 onward of `[[5, 3, 4], [9, 0, 2]]` leaves `[3, 4]` and `[0, 2]`, of lengths `5` and `2`.

```python
w=t.tensor([[5.,3.,4.],[9.,0.,2.]])[:,1:]
print(w/w.norm(dim=1,keepdim=True))
# Hidden checks
assert t.allclose(w/w.norm(dim=1,keepdim=True),t.tensor([[.6,.8],[0.,1.]]))
```

Built first, then normalized: `[0.6, 0.8]` for the summed vector, and unit rows `[0.6, 0.8]` and `[0, 1]` for the slice.

## Faded practice

### q995
Return unit rows, shape (m, n). x: float (m,n), every row nonzero.

```python starter
import torch as t

def solve(x):
    return x/x._____(_____=_____,_____=_____)
```

```python solution
import torch as t

def solve(x):
    return x/x.norm(dim=1,keepdim=True)
```

### q996
Return each row rescaled to length three, shape (m, n). x: float (m,n), every row nonzero.

```python starter
import torch as t

def solve(x):
    unit=x/_____
    return _____
```

```python solution
import torch as t

def solve(x):
    unit=x/x.norm(dim=1,keepdim=True)
    return 3*unit
```

## Solo practice

### q997
Return the distance of each row from the origin, shape (m,). x: float (m,n), every row nonzero.

### q999
Return how much each row must be multiplied by to become unit length, shape (m,). x: float (m,n), every row nonzero.

### q1000
Return the unit direction of the sum of all rows, shape (n,); the sum is nonzero. x: float (m,n), every row nonzero.

### q1002
Return the row index with greatest distance from the origin, as a scalar tensor; ties choose first. x: float (m,n), every row nonzero.

### q1073
Return the component of each unit row direction on the first coordinate axis, shape (m,). x: float (m,n), every row nonzero.

### q50085
D = t.tensor([[1., 2., 2.], [0., 3., 4.], [2., 0., 0.]]) holds one ray direction per row. What is t.linalg.norm(D, dim=1)?

### q1001
Drop coordinate 0 of each row, then return the unit direction of the coordinates that remain (1 through n-1), shape (m,n-1). x: float (m,n), n ≥ 2, every row nonzero in coordinates 1 through n-1.

### q1071
Shorten rows longer than one to unit length; preserve shorter rows, shape (m,n). x: float (m,n), every row nonzero.

### q1072
Return a matrix of row-length ratios: entry i,j is length of row i divided by length of row j, shape (m,m). x: float (m,n), every row nonzero.

### q998
Return one unit direction per row, shape (m, n). x: float (m,n), every row nonzero.

## Integrated practice

### q1003
Return distances between every pair of rows, shape (m,m). x: float (m,n), every row nonzero.

### q1004
Return the unit direction from the first row to every other row, shape (m-1,n); duplicate rows stay zero. x: float (m,n), every row nonzero.

### q1005
Return the length of the average of unit row directions, as a scalar tensor. x: float (m,n), every row nonzero.

### q1682
Return the longest row scaled to unit length, shape (n,). x: float (m,n), every row nonzero.

### q1683
Return x scaled by ONE number so that its longest row has length L, shape (m,n). x: float (m,n) with a nonzero entry; L > 0.

### q1684
Return which rows already have unit length (within 1e-6) as a list of bools, and their count. x: float (m,n).

### q1685
Return unit rows with every all-zero row left as zero, shape (m,n), no division by zero. x: float (m,n).

## Misconceptions

- **`norm()` with no `dim` gives row lengths.** It gives one number for the whole matrix; the axis must be named.
- **An `(m,)` length divides each row.** It lines up with the columns; use `keepdim=True` to get `(m, 1)`.
- **Normalizing changes the direction.** Every coordinate is scaled by the same factor, so only the length changes.
- **A zero row normalizes to zero on its own.** It divides by zero and becomes `nan`; guard the denominator with `where`.
