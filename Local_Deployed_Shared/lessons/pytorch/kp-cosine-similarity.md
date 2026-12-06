---
kc: tensor.cosine-similarity
title: Cosine similarity
new_syntax: []
concepts: [alignment, all-pairs, read-table]
supporting: ['tensor.row-normalization', 'torch.dot-matmul-patterns', 'torch.transpose-axes', 'torch.argmin-argmax']
previews: []
faded: [1006, 1007, 1008, 1009]
guided: []
independent: [1813, 1010, 1013, 1012, 1814, 1015, 1075, 1011, 1014, 1074, 1076]
integrated: [1016, 1017, 1018, 1698, 1699, 1700, 1701]
---

## Concept: A dot product measures alignment

To compare two vectors by direction alone we need one number that is large when they point the same way and small when they point apart, whatever their lengths. The dot product is the starting point.

The dot product multiplies matching coordinates and adds the products. For `a = [2, 1]` and `b = [3, -1]` that is `2·3 + 1·(-1) = 5`. `a @ b` is the same computation in one operator.

```python
import torch as t
a=t.tensor([2.,1.])
b=t.tensor([3.,-1.])
print((a*b).sum())
print(a@b)
# Hidden checks
assert float((a*b).sum())==5 and float(a@b)==5
```

On its own the dot product mixes two things: how aligned the vectors are and how long they are. Double `b` and the dot product doubles, though no direction changed.

```python
print(a@(2*b))
# Hidden checks
assert float(a@(2*b))==10
```

Unit vectors remove the length. For two unit vectors the dot product is the cosine of the angle between them: `1` pointing the same way, `0` at right angles, `-1` pointing opposite ways.

```python
u=t.tensor([1.,0.])
v=t.tensor([0.,1.])
print(u@u, u@v, u@(-u))
# Hidden checks
assert [float(u@u),float(u@v),float(u@(-u))]==[1,0,-1]
```

So the cosine similarity of `a` and `b` is: divide each by its length, then take the dot product. It always lies in `[-1, 1]`.

```python
cos=(a/a.norm())@(b/b.norm())
print(cos)
# Hidden checks
assert t.allclose(cos,t.tensor(5/(5**.5*10**.5)))
```

## Worked example: Computing the cosine similarity of two vectors

The problem: how aligned are `p = [3, 4]` and `q = [8, 6]`? Then score two pairs of rows at once.

The idea that applies is cosine similarity: normalize both vectors, then take the dot product. Map the givens: two vectors of `d = 2` coordinates; neither is zero, so both lengths can be divided by.

The raw dot product first, to see why it is not the answer: `3·8 + 4·6 = 48`, a number that grows with the lengths.

```python
import torch as t
p=t.tensor([3.,4.])
q=t.tensor([8.,6.])
print(p@q)
# Hidden checks
assert float(p@q)==48
```

The lengths: `5` and `10`.

```python
print(p.norm(), q.norm())
# Hidden checks
assert float(p.norm())==5 and float(q.norm())==10
```

Divide each vector by its own length: the unit vectors `[0.6, 0.8]` and `[0.8, 0.6]`.

```python
pu=p/p.norm()
qu=q/q.norm()
print(pu, qu)
# Hidden checks
assert t.allclose(pu,t.tensor([.6,.8])) and t.allclose(qu,t.tensor([.8,.6]))
```

Dot product of the unit vectors: `0.6·0.8 + 0.8·0.6 = 0.96`.

```python
print(pu@qu)
# Hidden checks
assert t.allclose(pu@qu,t.tensor(.96))
```

The same move works on many pairs at once when the pairs are matching rows of two matrices: row `0` with row `0`, row `1` with row `1`. Normalize the rows, multiply entry by entry, and add along the coordinate axis, `dim=1`. Here `P` holds `p` and `[1, 0]`, and `Q` holds `q` and `[0, 2]`.

```python
P=t.tensor([[3.,4.],[1.,0.]])
Q=t.tensor([[8.,6.],[0.,2.]])
Pu=P/P.norm(dim=1,keepdim=True)
Qu=Q/Q.norm(dim=1,keepdim=True)
print((Pu*Qu).sum(dim=1))
# Hidden checks
assert t.allclose((Pu*Qu).sum(dim=1),t.tensor([.96,0.]))
```

The cosine similarity of `p` and `q` is `0.96`: nearly the same direction. It equals the raw `48` divided by both lengths, `48 / (5·10)`. Row by row, the pairs score `0.96` and `0`.

## Faded practice

### q1006
Return all row dot products, shape (m,n). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    return x@y.T
```

### q1007
Return lengths of every candidate row, shape (n,1). y: candidates (n,d). Float tensors with nonzero rows.

```python starter
import torch as t

def solve(y):
    pass
```

```python solution
import torch as t

def solve(y):
    return y.norm(dim=1,keepdim=True)
```

## Concept: Every row meets every other row

Search and attention compare MANY vectors at once: `m` queries against `n` candidates. The answer is an `(m, n)` table with the similarity of query `i` and candidate `j` at `[i, j]`.

Step one is the move from the previous lesson: make every row a unit row. `x` is `(m, d)` and `y` is `(n, d)`; dividing each by its `(m, 1)` or `(n, 1)` column of lengths keeps those shapes.

```python
import torch as t
x=t.tensor([[2.,0.],[0.,3.]])
y=t.tensor([[5.,0.],[-1.,0.],[0.,4.]])
a=x/x.norm(dim=1,keepdim=True)
b=y/y.norm(dim=1,keepdim=True)
print(a)
print(b)
# Hidden checks
assert a.tolist()==[[1.,0.],[0.,1.]]
assert b.tolist()==[[1.,0.],[-1.,0.],[0.,1.]]
```

Step two is one matrix product. `a @ b.T` is `(m, d) @ (d, n)`: the inner `d` axes match and are summed away, and every row of `a` meets every row of `b`. That is every dot product at once.

```python
s=a@b.T
print(s)
# Hidden checks
assert s.tolist()==[[1.,-1.,0.],[0.,0.,1.]]
```

Read the table by row: row `0` is query `0` against all three candidates, `1, -1, 0`. Transposing `b` and not `a` is what puts queries down the rows. `s.T` flips the table to `(n, m)`, candidates down the rows, with the same numbers.

```python
print(s.T)
# Hidden checks
assert s.T.shape==(3,2)
```

Comparing every query with ONE candidate needs no table: a matrix times a single vector, `a @ b[0]`, gives one similarity per query, shape `(m,)`.

```python
print(a@b[0])
# Hidden checks
assert (a@b[0]).tolist()==[1.,0.]
```

## Worked example: Building a query-candidate similarity table

The problem: queries `x = [[6, 8], [0, -5]]`, candidates `y = [[2, 0], [0, 3], [-4, -3]]`. Build the `(m, n)` table of cosine similarities, then its `(n, m)` transpose, then the similarities against the first candidate only.

The idea: unit rows, then `a @ b.T`. Map the givens: `m = 2` queries, `n = 3` candidates, `d = 2` coordinates, so the table is `(2, 3)`.

Unit rows, each divided by its own length.

```python
import torch as t
x=t.tensor([[6.,8.],[0.,-5.]])
y=t.tensor([[2.,0.],[0.,3.],[-4.,-3.]])
a=x/x.norm(dim=1,keepdim=True)
b=y/y.norm(dim=1,keepdim=True)
print(a)
print(b)
# Hidden checks
assert t.allclose(a,t.tensor([[.6,.8],[0.,-1.]]))
assert t.allclose(b,t.tensor([[1.,0.],[0.,1.],[-.8,-.6]]))
```

The table. Query `0` against candidate `2` is `0.6·(-0.8) + 0.8·(-0.6) = -0.96`.

```python
s=a@b.T
print(s)
# Hidden checks
assert t.allclose(s,t.tensor([[.6,.8,-.96],[0.,-1.,.6]]))
```

Candidates down the rows instead: the transpose, `(3, 2)`.

```python
print(s.T)
# Hidden checks
assert t.allclose(s.T,t.tensor([[.6,.8,-.96],[0.,-1.,.6]]).T)
```

Against the first candidate only, `[1, 0]`: one number per query.

```python
print(a@b[0])
# Hidden checks
assert t.allclose(a@b[0],t.tensor([.6,0.]))
```

The table is `[[0.6, 0.8, -0.96], [0, -1, 0.6]]`; against candidate `0` the queries score `0.6` and `0`.

## Faded practice

### q1008
Return cosine similarities, shape (m,n). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    a=x/x.norm(dim=1,keepdim=True)
    b=y/y.norm(dim=1,keepdim=True)
    s=a@b.T
    return s
```

## Concept: A table answers per-query questions

Once the `(m, n)` table exists, every question about "each query" is a reduction along the candidate axis, `dim=1`, which leaves one number per query. These are tools from earlier lessons applied to `s`.

```python
import torch as t
s=t.tensor([[1.,-1.,0.],[0.,0.,1.]])
print(s.max(dim=1)[0])
print(s.argmax(dim=1))
print(s.mean(dim=1))
# Hidden checks
assert s.max(dim=1)[0].tolist()==[1.,1.]
assert s.argmax(dim=1).tolist()==[0,2]
assert t.allclose(s.mean(dim=1),t.tensor([0.,1/3]))
```

`s.max(dim=1)` returns two things, the values and their positions; `[0]` keeps the values. `argmax` gives only the positions: the index of each query's nearest candidate.

The sign of a cosine says which side of a right angle a pair lies on. A comparison gives a Boolean table; summing it along `dim=1` counts the `True` entries per query.

```python
print(s<0)
print((s>0).sum(dim=1))
# Hidden checks
assert (s<0).tolist()==[[False,True,False],[False,False,False]]
assert (s>0).sum(dim=1).tolist()==[1,1]
```

`1 - s` turns similarity into a distance-like score: `0` for the same direction, up to `2` for opposite ones.

```python
print(1-s)
# Hidden checks
assert (1-s).tolist()==[[0.,2.,1.],[1.,1.,0.]]
```

One more pattern compares each query with a SUMMARY of the candidates: add the unit candidate rows into one vector, normalize it, and take `a @` that vector. If the candidates cancel, the sum is zero; clamping its length at a tiny positive number turns the division into zeros instead of NaN.

```python
b=t.tensor([[1.,0.],[-1.,0.]])
v=b.sum(dim=0)
print(v/v.norm().clamp(min=1e-30))
# Hidden checks
assert (v/v.norm().clamp(min=1e-30)).tolist()==[0.,0.]
```

## Worked example: Reading each query's answers off the table

The problem: with the table from the last example, `s = [[0.6, 0.8, -0.96], [0, -1, 0.6]]`, find for each query its best similarity and best candidate, its mean similarity, which pairs have a negative cosine, how many have a positive one, and `1 - s`. Then compare each query with the summary direction of the candidates.

The idea: every per-query answer is a reduction or comparison along `dim=1`. Map the givens: `m = 2` rows, `n = 3` columns.

Start from the table itself.

```python
import torch as t
s=t.tensor([[.6,.8,-.96],[0.,-1.,.6]])
print(s.shape)
# Hidden checks
assert s.shape==(2,3)
```

Best value and best candidate per query: `0.8` at candidate `1`, and `0.6` at candidate `2`.

```python
print(s.max(dim=1)[0])
print(s.argmax(dim=1))
# Hidden checks
assert t.allclose(s.max(dim=1)[0],t.tensor([.8,.6]))
assert s.argmax(dim=1).tolist()==[1,2]
```

Mean per query: `(0.6 + 0.8 - 0.96) / 3` and `(0 - 1 + 0.6) / 3`. The best minus the mean says how far the winner stands out.

```python
mean=s.mean(dim=1)
print(mean)
print(s.max(dim=1)[0]-mean)
# Hidden checks
assert t.allclose(mean,t.tensor([.44/3,-.4/3]))
```

Signs: negative cosines are an angle of more than 90 degrees. Query `0` has two positive pairs, query `1` one.

```python
print(s<0)
print((s>0).sum(dim=1))
# Hidden checks
assert (s<0).tolist()==[[False,False,True],[False,True,False]]
assert (s>0).sum(dim=1).tolist()==[2,1]
```

Distance-like scores, `1 - s`.

```python
print(1-s)
# Hidden checks
assert t.allclose((1-s)[0],t.tensor([.4,.2,1.96]))
```

Summary direction needs the unit candidate rows `b` from the last example, `[[1, 0], [0, 1], [-0.8, -0.6]]`, and the unit queries `a`. The unit candidates add to `[0.2, 0.4]`, which normalizes to about `[0.447, 0.894]`; each query's similarity to it is one dot product, `(0.6·0.2 + 0.8·0.4) / 0.447 ≈ 0.984` for query `0`.

```python
a=t.tensor([[.6,.8],[0.,-1.]])
b=t.tensor([[1.,0.],[0.,1.],[-.8,-.6]])
v=b.sum(dim=0)
d=v/v.norm().clamp(min=1e-30)
print(a@d)
# Hidden checks
assert t.allclose(v,t.tensor([.2,.4]))
assert t.allclose(a@d,t.tensor([2.2,-2.])/5**.5)
```

Query `0` matches candidate `1` best (`0.8`); query `1` matches candidate `2` (`0.6`); against the summary direction they score about `0.984` and `-0.894`.

## Faded practice

### q1009
Return the largest cosine similarity per query, shape (m,). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    a=x/x.norm(dim=1,keepdim=True)
    b=y/y.norm(dim=1,keepdim=True)
    s=a@b.T
    return s.max(dim=1)[0]
```

## Solo practice

### q1813
Return the cosine similarity of two vectors as a scalar tensor. a, b: float (d,), both nonzero.

### q1010
Return cosine similarity of each query to the first candidate, shape (m,). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1013
Return each query’s mean cosine similarity to the candidates, shape (m,). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1012
Return nearest candidate indices by cosine similarity, shape (m,); ties choose first. x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1814
Return the cosine similarity of row i of x with row i of y, for every i, shape (m,). x, y: float (m,d), every row nonzero.

### q1015
Return one minus the cosine similarity of each query-candidate pair, shape (m,n). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1075
Return, for each query, how many candidates have a strictly positive cosine similarity with it, shape (m,). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1011
Return the cosine similarity of every candidate with every query, candidates down the rows, shape (n,m). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1014
Return a Boolean matrix marking each query-candidate pair whose cosine similarity is negative (angle over 90 degrees), shape (m,n). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1074
Return each query’s largest cosine similarity minus its mean cosine similarity over the candidates, shape (m,). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1076
Normalize every candidate row, add them into one vector and normalize that vector; return each query’s cosine similarity with it, shape (m,). If the normalized candidates sum to zero, return zeros. x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

## Integrated practice

### q1016
Return the original candidate vector closest in direction to each query, shape (m,d). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1017
Return Euclidean distances between normalized query and candidate directions, shape (m,n). x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1018
Return each query’s similarity to the unit direction of the candidate centroid, shape (m,). Candidate mean is nonzero. x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1698
Return, for each candidate, how many queries have it as their nearest candidate by cosine similarity (every query has a unique nearest candidate), shape (n,), int64. x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1699
Return the mean cosine similarity over all ordered pairs of DISTINCT candidates, as a scalar tensor. y: candidates (n,d), n ≥ 2. Float tensor with nonzero rows.

### q1700
Return whether each query's nearest candidate by cosine similarity is also its nearest candidate by Euclidean distance between the ORIGINAL vectors, shape (m,), Boolean; ties choose the earlier candidate on both sides. x: queries (m,d); y: candidates (n,d). Float tensors with nonzero rows.

### q1701
Return the SECOND-nearest candidate index for each query by cosine similarity (every query has a unique nearest candidate; among the rest, ties choose the earlier candidate), shape (m,), int64. x: queries (m,d); y: candidates (n,d) with n ≥ 2. Float tensors with nonzero rows.

## Misconceptions

- **A larger dot product means more similar.** Only after normalizing; before, it also grows with length.
- **`a @ b` compares all pairs.** With two matrices of shape `(m, d)` and `(n, d)` it fails unless `d = n`; the candidate matrix must be transposed.
- **Normalizing the table normalizes the inputs.** Cosine similarity divides each *input row* by its length before the product; scaling the result afterwards is a different quantity.
- **The result can exceed `1`.** For unit rows it cannot, beyond a rounding hair such as `1.0000002`; a value clearly above `1` means something was not normalized.
