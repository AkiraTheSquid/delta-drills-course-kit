---
kc: tensor.indexed-selection
title: Selecting one entry per row
new_syntax: ['Tensor.gather', 'Tensor.abs']
concepts: [paired-indices, gather]
supporting: ['torch.slicing-views', 'torch.ranges', 'torch.axis-reductions', 'torch.broadcasting-rules']
previews: []
faded: [1020, 1022, 1019, 1021]
guided: []
independent: [1023, 1024, 1025, 1026, 1027, 1028, 1077, 1078, 1079]
integrated: [1029, 1030, 1031, 1686, 1687, 1688, 1689]
---

## Concept: Paired index tensors pick one entry per row

Classifiers, games and lookups all need "the value at column `ids[i]` of row `i`": the score given to the true class, the reward of the chosen action. Integer tensors used as indices do this.

An integer tensor used as an index is a list of requests. `prices[items]` returns the entries at those positions, in request order, repeats included. Indexing is not sorting and not de-duplication.

```python
import torch as t
prices=t.tensor([4.,7.,2.])
items=t.tensor([2,0,2])
print(prices[items])
# Hidden checks
assert prices[items].tolist()==[2.,4.,2.]
```

With two index tensors of the same shape, one per axis, the requests are PAIRED position by position: `x[rows, cols]` returns `x[rows[0], cols[0]]`, then `x[rows[1], cols[1]]`, and so on. The result has the shape of the index tensors, not of `x`. (Index tensors of different shapes are first broadcast against each other; this lesson only pairs equal shapes.)

```python
x=t.tensor([[10.,20.,30.],[40.,50.,60.]])
rows=t.tensor([1,0])
cols=t.tensor([0,2])
print(x[rows,cols])
# Hidden checks
assert x[rows,cols].tolist()==[40.,30.]
```

For "one entry per row" the row index is just `0, 1, 2, …`, which is `t.arange(b)`, and the column index is `ids`. So `x[t.arange(b), ids]` has shape `(b,)`.

```python
ids=t.tensor([2,0])
print(x[t.arange(2),ids])
# Hidden checks
assert x[t.arange(2),ids].tolist()==[30.,40.]
```

The row index must be written out. `x[:, ids]` means something else: a slice on the row axis is CROSSED with the column requests, not paired, so every row is read at every requested column, shape `(b, b)`.

```python
print(x[:,ids])
# Hidden checks
assert x[:,ids].tolist()==[[30.,10.],[60.,40.]]
```

## Worked example: Picking each example's score for its true class

The problem: a batch of three examples has logits for four classes, and `y` holds each example's true class. Find each example's true-class score, then use those scores: compare them with each row's best score, find the largest one, list them in reverse order, and count how often each class was requested.

The idea that applies is paired indexing. Map the givens: `b = 3` rows, so the row index is `t.arange(3)`; the column index is `y`.

```python
import torch as t
logits=t.tensor([[1.,5.,2.,0.],[3.,1.,4.,6.],
                 [0.,0.,2.,9.]])
y=t.tensor([1,2,3])
true_scores=logits[t.arange(3),y]
print(true_scores)
# Hidden checks
assert true_scores.tolist()==[5.,4.,9.]
```

Each row's best score is a reduction along `dim=1`; `[0]` keeps the values. The gap to the best is a subtraction, and "is it the best?" is a comparison.

```python
best=logits.max(dim=1)[0]
print(best)
print(best-true_scores)
print(true_scores==best)
# Hidden checks
assert best.tolist()==[5.,6.,9.]
assert (best-true_scores).tolist()==[0.,2.,0.]
assert (true_scores==best).tolist()==[True,False,True]
```

The largest true-class score over the whole batch: `.max()` with no axis gives one number.

```python
print(true_scores.max())
# Hidden checks
assert true_scores.max().item()==9.
```

Reverse order is another list of requests: positions `2, 1, 0`, which `t.arange(2,-1,-1)` writes out.

```python
print(true_scores[t.arange(2,-1,-1)])
# Hidden checks
assert true_scores[t.arange(2,-1,-1)].tolist()==[9.,4.,5.]
```

How often was each class requested? Compare `y` as a column with every class number as a row: a `(3, 4)` table of `True`/`False`, one row per request. Summing down `dim=0` counts each class.

```python
hits=y[:,None]==t.arange(4)
print(hits.sum(dim=0))
# Hidden checks
assert hits.sum(dim=0).tolist()==[0,1,1,1]
```

For contrast, the crossed form `logits[:, y]` reads columns 1, 2 and 3 of every row, `(3, 3)`; only its diagonal is the paired answer.

```python
crossed=logits[:,y]
print(crossed)
# Hidden checks
assert crossed.shape==(3,3) and crossed[1,1].item()==4.
```

The true-class scores are `5, 4, 9`; examples 0 and 2 scored their true class highest, example 1 is `2` short of its best.

## Faded practice

### q1020
Return requested values as a vector, shape (b,). x: float (b,c); ids: one valid column index per row (b,).

```python starter
import torch as t

def solve(x,ids):
    pass
```

```python solution
import torch as t

def solve(x,ids):
    return x[t.arange(x.shape[0]),ids]
```

### q1022
Return requested values minus each row’s mean, shape (b,). x: float (b,c); ids: one valid column index per row (b,).

```python starter
import torch as t

def solve(x,ids):
    pass
```

```python solution
import torch as t

def solve(x,ids):
    return x[t.arange(len(ids)),ids]-x.mean(dim=1)
```

## Concept: Gather picks one entry per row from an index with as many axes as the input

`x.gather(dim, index)` picks one entry from each row: for every row of `x`, you name the one column to read. The column numbers go in `index`, a tensor with the same number of axes as `x` (for a 2D `x`, one column number per row, written as a column), and the answer comes back in the shape of `index`.

Start with the smallest case. Two rows, one column number per row, written as a `(2, 1)` column:

```python
import torch as t
x=t.tensor([[2.,-7.,5.],[8.,4.,-9.]])
cols=t.tensor([[1],[2]])
picked=x.gather(1,cols)
print(picked)
# Hidden checks
assert picked.tolist()==[[-7.],[-9.]]
```

Row 0 read its column 1, row 1 read its column 2. The `1` in `gather(1, cols)` says the numbers inside `cols` are column positions; the row each number applies to is simply the row of `cols` it sits in. That is why `index` needs a full set of axes: gather fills the output one cell at a time, and every cell of `index` has to say where on each axis of `x` to look.

Notice the result is `(2, 1)`, not `(2,)`. Gather always returns the shape of `index`. When a contract asks for `(b,)`, squeeze that last axis:

```python
print(picked.shape, picked.squeeze(1).shape)
# Hidden checks
assert picked.shape==(2,1) and picked.squeeze(1).shape==(2,)
```

Usually the column numbers arrive as a flat `(b,)` vector. `ids[:, None]` adds the missing axis and turns it into the `(b, 1)` gather wants:

```python
ids=t.tensor([1,2])
print(ids.shape, ids[:,None].shape)
print(x.gather(1,ids[:,None]))
# Hidden checks
assert ids[:,None].shape==(2,1) and x.gather(1,ids[:,None]).tolist()==[[-7.],[-9.]]
```

Why keep the extra axis instead of squeezing it away? Because the picked value often has to go back against its own row. A `(b, 1)` result lines up with a `(b, c)` matrix, so one subtraction removes each row's chosen entry from the whole row:

```python
print(x-x.gather(1,ids[:,None]))
# Hidden checks
assert (x-x.gather(1,ids[:,None])).tolist()==[[9.,0.,12.],[17.,13.,0.]]
```

One more tool this segment uses: `x.abs()` drops the sign of every entry. It answers "how far from zero" questions, where a chosen logit of `-3` and one of `3` count the same:

```python
print(picked.abs())
# Hidden checks
assert picked.abs().tolist()==[[7.],[9.]]
```

## Worked example: Centring each row on its reported sensor

The problem: each row of `readings` is one set of sensor readings, and `ids` names the sensor to report for each row. Report those values as a flat vector, centre every row on its reported value, and compare each report with the first row's.

The idea that applies is gather along `dim=1`. Map the givens: `b = 2` rows of `c = 3` readings; gather wants the index as a `(b, 1)` column, so `ids[:, None]`.

```python
import torch as t
readings=t.tensor([[3.,-1.,6.],[0.,5.,-2.]])
ids=t.tensor([2,1])
picked=readings.gather(1,ids[:,None])
print(picked.shape, picked)
# Hidden checks
assert picked.shape==(2,1) and picked.tolist()==[[6.],[5.]]
```

Because `picked` is `(2, 1)`, subtracting it from the `(2, 3)` readings broadcasts one value across each row. The reported sensor reads zero in every row, and `abs` then gives each other sensor's distance from it.

```python
centred=readings-picked
print(centred.abs())
# Hidden checks
assert centred.abs().tolist()==[[3.,7.,0.],[5.,0.,7.]]
```

A flat `(b,)` report: `[:, 0]` takes column 0 of the `(b, 1)` result, the same as `squeeze(1)`.

```python
v=picked[:,0]
print(v)
# Hidden checks
assert v.tolist()==[6.,5.]
```

How far is each report from the first row's? Subtract `v[0]` from every entry, then `abs`.

```python
print((v-v[0]).abs())
# Hidden checks
assert (v-v[0]).abs().tolist()==[0.,1.]
```

The reports are `6` and `5`; centred rows put a zero at each reported sensor; the second report is `1` away from the first.

## Faded practice

### q1019
Return requested value per row, shape (b,1). x: float (b,c); ids: one valid column index per row (b,).

```python starter
import torch as t

def solve(x,ids):
    pass
```

```python solution
import torch as t

def solve(x,ids):
    return x.gather(1,ids[:,None])
```

### q1021
Return the sum of requested values, as a scalar tensor. x: float (b,c); ids: one valid column index per row (b,).

```python starter
import torch as t

def solve(x,ids):
    pass
```

```python solution
import torch as t

def solve(x,ids):
    return x.gather(1,ids[:,None]).sum()
```

## Solo practice

### q1023
Return the requested value of every row, shape (b,). x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1024
Return the gap from each requested value to its row’s maximum, shape (b,). x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1025
Return whether the requested value is a row maximum, shape (b,); ties count as maxima. x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1026
Return the requested values in reverse row order (last row first), shape (b,). x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1027
Return each row after subtracting its requested value, shape (b,c). x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1028
Return a (b,b) table whose column j is column ids[j] of x across all rows, in request order. x: float (b,c); ids: one valid column index per row (b,).

### q1077
Return the largest requested value over all rows, as a scalar tensor. x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

### q1078
Return how many times each column index 0..c-1 appears in ids, shape (c,). x: float (b,c); ids: one valid column index per row (b,).

### q1079
Return the absolute difference between each requested value and the requested value of the first row, shape (b,). x: float (b,c); ids: one valid column index per row (b,). The requested value of row i is x[i, ids[i]].

## Integrated practice

### q1029
Return the sum of absolute requested values, as a scalar tensor. x: float (b,c); ids: one valid column index per row (b,).

### q1030
Return the requested value divided by the sum of absolute values in its row, shape (b,). Rows have positive absolute sum. x: float (b,c); ids: one valid column index per row (b,).

### q1031
Return each row’s zero-based rank of its requested value: count entries strictly greater, shape (b,). Ties share a rank. x: float (b,c); ids: one valid column index per row (b,).

### q1686
Return each row's requested value minus the mean of the row's OTHER entries, shape (b,). x: float (b,c), c ≥ 2; ids: one valid column index per row (b,).

### q1687
Return the two requested values per row, shape (b,2), and their per-row difference, shape (b,). x: float (b,c); ids: two valid column indices per row (b,2).

### q1688
Return a copy in which each row's requested entry and its first entry have swapped places, plus the untouched input. x: float (b,c); ids: one valid column index per row (b,).

### q1689
Return one requested ROW per column minus that column's mean, shape (c,). x: float (b,c); ids: one valid row index per column (c,).

## Misconceptions

- **`x[:, ids]` picks one entry per row.** A slice is crossed with the requests, not paired: the result is `(b, b)`. Pairing needs an explicit row index.
- **Gather's output has the shape of `x`.** It has the shape of `index`; a `(b, 1)` index gives a `(b, 1)` result even when `x` is `(b, c)`.
- **Repeated requests are collapsed.** Indexing returns one value per request, duplicates included; a basket with the same item twice is charged twice.
- **`abs` is only for negative numbers.** It is the distance from zero for every entry, which is what "how far" questions need regardless of sign.
