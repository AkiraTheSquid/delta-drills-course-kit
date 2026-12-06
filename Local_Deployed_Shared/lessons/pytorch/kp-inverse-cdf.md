---
kc: tensor.inverse-cdf
title: Sampling by inverse CDF
new_syntax: ['Tensor.cumsum']
concepts: [interval-partition, boundary-count]
supporting: ['torch.axis-reductions', 'torch.broadcasting-rules', 'torch.random-threading', 'tensor.indexed-selection', 'torch.argmin-argmax', 'torch.dtype-astype', 'tensor.stable-probabilities']
previews: []
faded: [1058, 1059, 1060, 1061]
guided: []
independent: [1063, 1062, 1064, 1087, 1065, 1088, 1086, 1067, 1066]
integrated: [1068, 1069, 1070]
---

## Concept: Probabilities partition the unit interval

To sample a class from probabilities `p` of `k` classes, picture a dart landing uniformly between `0` and `1`, and give each class a slice of that interval whose width is its probability. A uniform dart lands in a slice with probability equal to the slice's width, so it picks each class with exactly the right probability.

The slices sit end to end. Class `0` owns `[0, p[0])`, class `1` owns `[p[0], p[0]+p[1])`, and so on: the right endpoint of class `j` is the running total `p[0] + … + p[j]`. `p.cumsum(dim=0)` returns every running total in one call. The last one is `1`, because the probabilities sum to one.

```python
import torch as t
p=t.tensor([.25,.5,.25])
ends=p.cumsum(dim=0)
print(ends)
# Hidden checks
assert ends.tolist()==[.25,.75,1.]
```

Each slice starts where it ends minus its own width: left endpoints are `ends - p`. The first is always `0`.

```python
starts=ends-p
print(starts)
# Hidden checks
assert starts.tolist()==[0.,.25,.75]
```

The middle of each slice is halfway along it: `ends - p / 2`.

```python
print(ends-p/2)
# Hidden checks
assert (ends-p/2).tolist()==[.125,.5,.875]
```

Slices include their LEFT endpoint and exclude their right one, so `0.0` belongs to class `0` and a dart exactly on an endpoint belongs to the next class. A class with probability `0` gets a slice of width `0`, `[a, a)`, which contains nothing: it can never be picked.

Running totals depend on order: each slice begins where the previous one ended, so the same probabilities in another order give different endpoints.

```python
print(t.tensor([.5,.25,.25]).cumsum(dim=0))
# Hidden checks
assert t.tensor([.5,.25,.25]).cumsum(dim=0).tolist()==[.5,.75,1.]
```

## Worked example: Laying out each class's slice of the unit interval

The problem: four classes with probabilities `p = [0.125, 0, 0.5, 0.375]`. Find every slice's right endpoint, left endpoint and midpoint, and say which slice is empty.

The idea that applies: right endpoints are running totals, and the rest follow from them. Map the givens: `k = 4`, so every answer has shape `(4,)`; class `1` has probability `0`.

Right endpoints, the running totals.

```python
import torch as t
p=t.tensor([.125,0.,.5,.375])
ends=p.cumsum(dim=0)
print(ends)
# Hidden checks
assert ends.tolist()==[.125,.125,.625,1.]
```

Left endpoints: each right endpoint minus its own width.

```python
starts=ends-p
print(starts)
# Hidden checks
assert starts.tolist()==[0.,.125,.125,.625]
```

Midpoints, halfway along each slice.

```python
mids=ends-p/2
print(mids)
# Hidden checks
assert mids.tolist()==[.0625,.125,.375,.8125]
```

Class `1` starts and ends at `0.125`: its slice `[0.125, 0.125)` is empty, so no dart selects it.

```python
print(starts==ends)
# Hidden checks
assert (starts==ends).tolist()==[False,True,False,False]
```

The slices are `[0, 0.125)`, empty, `[0.125, 0.625)` and `[0.625, 1)`.

## Faded practice

### q1058
Return the cumulative interval right endpoints, shape (k,). p: class probabilities (k,), nonnegative, summing to one.

```python starter
import torch as t

def solve(p):
    pass
```

```python solution
import torch as t

def solve(p):
    return p.cumsum(dim=0)
```

### q1059
Return, for each draw, whether it lies at or beyond each interval's right endpoint, shape (n,k) Boolean. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

```python starter
import torch as t

def solve(p,u):
    pass
```

```python solution
import torch as t

def solve(p,u):
    return u[:,None]>=p.cumsum(dim=0)
```

## Concept: A draw's class is the number of endpoints it has passed

With the right endpoints in hand, the class of a draw `u` is the number of endpoints at or below it. A draw below the first endpoint has passed none and is class `0`; a draw that has passed one endpoint is class `1`, and so on.

For many draws at once, compare every draw with every endpoint. `u[:, None] >= ends` broadcasts an `(n, 1)` column of draws against the `(k,)` endpoints into an `(n, k)` Boolean table, one row per draw.

```python
import torch as t
p=t.tensor([.25,.5,.25])
u=t.tensor([.1,.25,.9])
ends=p.cumsum(dim=0)
table=u[:,None]>=ends
print(table)
# Hidden checks
assert table.tolist()==[[False,False,False],[True,False,False],[True,True,False]]
```

Summing each row along `dim=1` counts the endpoints passed: the class index. `>=` and not `>` is the left-endpoint rule: a draw of `0.25` has left the slice that ends there.

```python
idx=table.sum(dim=1)
print(idx)
# Hidden checks
assert idx.tolist()==[0,1,2]
```

A zero-width slice is skipped automatically: its endpoint equals the previous one, so a draw passes both or neither.

Once `idx` exists, every per-draw fact about its slice is a lookup with `idx` as the index list: its probability `p[idx]`, its left endpoint `(ends - p)[idx]`.

```python
print(p[idx])
print((ends-p)[idx])
# Hidden checks
assert p[idx].tolist()==[.25,.5,.25]
assert (ends-p)[idx].tolist()==[0.,.25,.75]
```

Counting how often each class was drawn is the label-count move: compare `idx` as a column with `t.arange(k)` and sum down `dim=0`. Dividing by `n` gives frequencies.

```python
counts=(idx[:,None]==t.arange(3)).sum(dim=0)
print(counts)
print(counts/len(u))
# Hidden checks
assert counts.tolist()==[1,1,1]
```

## Worked example: Sampling classes from draws and summarising the sample

The problem: `p = [0.125, 0, 0.5, 0.375]` and six draws `u = [0.0625, 0.125, 0.5, 0.625, 0.875, 0.25]`. Find each draw's class, the spread of the sampled classes, which draws picked the most probable class, the class counts and how far the frequencies are from `p`, each draw's position inside its slice and its slice's midpoint, `-log` of each sampled class's probability, and the fraction of draws above the expected class index.

The idea: count endpoints passed, then look everything else up with `idx`. Map the givens: `k = 4` classes, `n = 6` draws; per-draw answers are `(6,)`, per-class answers `(4,)`. Two draws sit exactly on endpoints.

The endpoint table and the class of each draw. The draw `0.125` passes BOTH endpoints at `0.125`, so it skips the empty class `1` and lands in class `2`.

```python
import torch as t
p=t.tensor([.125,0.,.5,.375])
u=t.tensor([.0625,.125,.5,.625,.875,.25])
ends=p.cumsum(dim=0)
idx=(u[:,None]>=ends).sum(dim=1)
print(idx)
# Hidden checks
assert idx.tolist()==[0,2,2,3,3,2]
```

The spread: largest sampled class minus smallest.

```python
print(idx.max()-idx.min())
# Hidden checks
assert (idx.max()-idx.min()).item()==3
```

The most probable class is `p.argmax()`, class `2`; compare every draw with it.

```python
print(idx==p.argmax())
# Hidden checks
assert (idx==p.argmax()).tolist()==[False,True,True,False,False,True]
```

Counts per class, then frequencies minus the requested probabilities. Class `2` came up exactly as often as asked; class `0` came up a little too often.

```python
counts=(idx[:,None]==t.arange(4)).sum(dim=0)
freq=counts/len(u)
print(counts)
print(freq-p)
# Hidden checks
assert counts.tolist()==[1,0,3,2]
assert t.allclose(freq-p,t.tensor([1/24,0.,0.,-1/24]))
```

Position inside the slice, as a fraction of its width: distance from the slice's left endpoint, divided by its width `p[idx]`. The draw `0.625` sits at the very start of class `3`, fraction `0`.

```python
starts=ends-p
pos=(u-starts[idx])/p[idx]
print(pos)
# Hidden checks
assert t.allclose(pos,t.tensor([.5,0.,.75,0.,2/3,.25]))
```

Each draw's slice midpoint is a lookup in the midpoints.

```python
print((ends-p/2)[idx])
# Hidden checks
assert (ends-p/2)[idx].tolist()==[.0625,.375,.375,.8125,.8125,.375]
```

`-log` of the probability of each sampled class: rare classes cost more.

```python
print(-p[idx].log())
# Hidden checks
assert t.allclose(-p[idx].log(),-t.tensor([.125,.5,.5,.375,.375,.5]).log())
```

The expected class index is `0·0.125 + 1·0 + 2·0.5 + 3·0.375 = 2.125`. Two draws, the two `3`s, are above it: a fraction of `1/3`.

```python
mean=(p*t.arange(4)).sum()
print(mean)
print((idx>mean).to(t.float32).mean())
# Hidden checks
assert mean.item()==2.125
assert t.allclose((idx>mean).to(t.float32).mean(),t.tensor(1/3))
```

The classes are `0, 2, 2, 3, 3, 2`: counts `1, 0, 3, 2`, the empty class never chosen, and a third of the draws above the expected index.

## Faded practice

### q1060
Return sampled class indices, shape (n,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

```python starter
import torch as t

def solve(p,u):
    pass
```

```python solution
import torch as t

def solve(p,u):
    return (u[:,None]>=p.cumsum(dim=0)).sum(dim=1)
```

### q1061
Return the probability of the class selected by each draw, shape (n,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

```python starter
import torch as t

def solve(p,u):
    pass
```

```python solution
import torch as t

def solve(p,u):
    idx=(u[:,None]>=p.cumsum(dim=0)).sum(dim=1)
    return p[idx]
```

## Solo practice

### q1063
Return the left endpoint of each class's interval, p[0] + ... + p[j-1] for class j (0 for class 0), shape (k,). p: class probabilities (k,), nonnegative, summing to one.

### q1062
Return the spread of the sampled class indices: largest minus smallest, as a scalar integer tensor. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1064
Return whether each draw selects the most probable class, shape (n,); ties choose first. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1087
Return -log p[j] of the class j each draw selects, shape (n,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1065
Return counts of sampled classes, shape (k,), including classes never sampled. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1088
Return the fraction of draws whose sampled class index is strictly greater than the expected index sum_j j * p[j], as a scalar tensor. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1086
Return the midpoint of the interval each draw selects, shape (n,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1067
Return each class's sampled frequency (its count divided by n) minus its probability p[j], shape (k,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1066
Return each draw's position inside its selected interval: (u[i] minus the interval's left endpoint) divided by the interval's width, shape (n,). p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

## Integrated practice

### q1068
Return counts of consecutive sampled-class transitions, shape (k,k); row is previous class, column is next. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1069
Return total probability mass of classes sampled at least once, as a scalar tensor. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

### q1070
Return expected class index under the empirical sample distribution minus its expectation under p, as a scalar tensor. p: class probabilities (k,), nonnegative, summing to one; u: uniform draws (n,) in [0,1). A draw selects the class whose probability interval contains it; intervals include their left endpoint.

## Misconceptions

- **The class is the endpoint nearest to the draw.** It is the count of endpoints at or below the draw; nearness would pick the wrong side of a boundary.
- **A zero-probability class can be hit by a boundary draw.** Its endpoint coincides with the previous one, so the count skips it.
- **`u >= ends` compares each draw with its own endpoint.** It needs `u[:, None]` to compare every draw with every endpoint; without the new axis the shapes do not line up.
- **The cumulative sum is order-free.** Reordering the probabilities moves every slice; the endpoints are running totals, not sorted values.
