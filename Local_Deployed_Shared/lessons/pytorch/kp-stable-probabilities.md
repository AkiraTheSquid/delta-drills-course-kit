---
kc: tensor.stable-probabilities
title: Stable softmax and log-softmax
new_syntax: ['Tensor.exp', 'Tensor.log']
concepts: [shift-invariance, log-space]
supporting: ['torch.axis-reductions', 'torch.elementwise-ops', 'torch.broadcasting-rules', 'torch.ranges']
previews: []
faded: [1032, 1033, 1034, 1035, 1728]
guided: []
independent: [1039, 1038, 103, 1036, 1037, 1080, 1081, 1040, 1041, 1082]
integrated: [1042, 1043, 1044, 1690, 1691, 1692, 1693]
---

## Concept: Only score differences matter

A classifier's raw outputs are logits: real-valued scores, one per class, that can be negative or huge. Softmax turns a row of scores into probabilities, and it does so in two moves.

Move one: exponentiate every score. `x.exp()` applies `e` to the power of each entry, so every result is positive, and a higher score gets a larger weight.

```python
import torch as t
x=t.tensor([[1.,2.,3.]])
e=x.exp()
print(e)
# Hidden checks
assert t.allclose(e,t.tensor([[2.7183,7.3891,20.0855]]),atol=1e-3)
```

Move two: divide each weight by its row's total, so the row sums to one. The total is `sum(dim=1, keepdim=True)`, a `(b, 1)` column that broadcasts back across the row.

```python
p=e/e.sum(dim=1,keepdim=True)
print(p)
print(p.sum(dim=1))
# Hidden checks
assert t.allclose(p,t.softmax(x,dim=1)) and t.allclose(p.sum(dim=1),t.ones(1))
```

Written as a formula, the probability of class `i` is `p_i = exp(x_i) / (exp(x_1) + … + exp(x_c))`: the top is one class's weight, the bottom is the row's total weight.

The two moves break on large scores. `exp(1000)` is larger than a float32 can hold (the limit is near `exp(88)`), so it becomes `inf`, and `inf / inf` is `nan`.

```python
big=t.tensor([[1000.,999.]])
print(big.exp())
print(big.exp()/big.exp().sum(dim=1,keepdim=True))
# Hidden checks
assert t.isinf(big.exp()).all()
assert t.isnan(big.exp()/big.exp().sum(dim=1,keepdim=True)).all()
```

The fix rests on one fact: subtracting the same number `c` from every score in a row leaves softmax unchanged. It multiplies every weight, top and bottom of the fraction, by the same factor `exp(-c)`, and that factor cancels.

Only the DIFFERENCES between scores survive. Shifting `[1, 2, 3]` down by `10` gives the same probabilities.

```python
s=x-10
ps=s.exp()/s.exp().sum(dim=1,keepdim=True)
print(ps)
# Hidden checks
assert t.allclose(ps,p)
```

The useful choice of `c` is the row's maximum. After the shift the largest score is `0`, so the largest weight is `exp(0) = 1`, every other weight is between `0` and `1`, and nothing can overflow. `max(dim=1, keepdim=True)[0]` gives that maximum as a `(b, 1)` column.

```python
z=big-big.max(dim=1,keepdim=True)[0]
w=z.exp()
print(z)
print(w/w.sum(dim=1,keepdim=True))
# Hidden checks
assert z.tolist()==[[0.,-1.]]
assert t.allclose(w/w.sum(dim=1,keepdim=True),t.softmax(big,dim=1))
```

## Worked example: Computing stable class probabilities and reading them

The problem: two rows of scores, `[2, 0, -1]` and `[700, 703, 700]`. Compute each row's class probabilities without overflow. Then read each distribution: its largest and smallest probability, the probability of class `0`, its expected class index, and how far it is from uniform.

The idea that applies: shift each row by its maximum, exponentiate, divide by the row total. Map the givens: `b = 2` rows, `c = 3` classes; the second row's scores would overflow, so the shift is required, not optional.

The row maxima, as a `(2, 1)` column: `2` and `703`.

```python
import torch as t
x=t.tensor([[2.,0.,-1.],[700.,703.,700.]])
m=x.max(dim=1,keepdim=True)[0]
print(m)
# Hidden checks
assert m.tolist()==[[2.],[703.]]
```

Shift: each score becomes "how far below the best". Both rows now top out at `0`.

```python
z=x-m
print(z)
# Hidden checks
assert z.tolist()==[[0.,-2.,-3.],[-3.,0.,-3.]]
```

Exponentiate: weights between `0` and `1`, with `1` at each row's best class.

```python
e=z.exp()
print(e)
# Hidden checks
assert t.allclose(e[0],t.tensor([1.,.1353,.0498]),atol=1e-4)
```

Divide by each row's total weight.

```python
p=e/e.sum(dim=1,keepdim=True)
print(p)
# Hidden checks
assert t.allclose(p,t.softmax(x,dim=1)) and t.allclose(p.sum(dim=1),t.ones(2))
```

Reading the distribution. Largest and smallest probability per row, and their ratio, are reductions along `dim=1`. Their ratio equals `exp(largest score - smallest score)`, here `exp(3)` in both rows.

```python
hi=p.max(dim=1)[0]
lo=p.min(dim=1)[0]
print(hi, lo, hi/lo)
# Hidden checks
assert t.allclose(hi/lo,t.tensor([3.,3.]).exp(),rtol=1e-4)
```

The probability of class `0` is column `0`.

```python
print(p[:,0])
# Hidden checks
assert t.allclose(p[:,0],t.softmax(x,dim=1)[:,0])
```

The expected class index weighs each index `0, 1, 2` by its probability and adds: `(p * t.arange(3)).sum(dim=1)`.

```python
print((p*t.arange(3)).sum(dim=1))
# Hidden checks
assert t.allclose((p*t.arange(3)).sum(dim=1),(p*t.tensor([0.,1.,2.])).sum(dim=1))
```

Distance from uniform: the uniform distribution gives each class `1/3`; square each difference and add along the row.

```python
print(((p-1/3)**2).sum(dim=1))
# Hidden checks
assert (((p-1/3)**2).sum(dim=1)>0).all()
```

A single vector, not a batch, uses the same three moves with plain `.max()` and `.sum()`, no `dim`.

```python
v=t.tensor([700.,703.,700.])
w=(v-v.max()).exp()
print(w/w.sum())
# Hidden checks
assert t.allclose(w/w.sum(),p[1])
```

Row `0` puts about `0.84` on class `0`; row `1` puts about `0.91` on class `1`. Both are exactly what the unshifted formula would give if floats had no limit.

## Faded practice

### q1032
Return row scores relative to each row’s maximum, shape (b,c). x: logits (b,c), finite float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    return x-x.max(dim=1,keepdim=True)[0]
```

### q1033
Return positive unnormalized weights after removing the largest row score, shape (b,c). x: logits (b,c), finite float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    z=x-x.max(dim=1,keepdim=True)[0]
    return z.exp()
```

### q1034
Return normalized class probabilities, shape (b,c). x: logits (b,c), finite float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    z=x-x.max(dim=1,keepdim=True)[0]
    e=z.exp()
    p=e/e.sum(dim=1,keepdim=True)
    return p
```

## Concept: Keep tiny probabilities in log space

Losses need LOG-probabilities, and the obvious route, softmax and then `log`, breaks on small probabilities. A probability like `exp(-1000)` underflows to exactly `0` in a float, and `log(0)` is `-inf`. `x.log()` is the natural logarithm, elementwise.

```python
import torch as t
x=t.tensor([[0.,-1000.]])
p=t.softmax(x,dim=1)
print(p)
print(p.log())
# Hidden checks
assert p[0,1].item()==0. and t.isinf(p.log()[0,1])
```

The remedy is to take the log of the formula before computing it. The log of a fraction is the log of the top minus the log of the bottom, and `log(exp(x_i)) = x_i`, so

`log p_i = x_i - log(exp(x_1) + … + exp(x_c))`.

The second term is the row's log-normalizer, called log-sum-exp. The log-probability is the score minus that one number per row.

The log-sum-exp needs the shift too, since `exp(x)` inside it overflows. With `m` the row maximum, `logsumexp(x) = m + log(sum(exp(x - m)))`: factoring `exp(m)` out of the sum and taking its log gives back `m`.

The sum on the right has a largest term of `exp(0) = 1`, so it is between `1` and `c`: it can neither overflow nor be `0`, and its log is finite.

```python
m=x.max(dim=1,keepdim=True)[0]
lse=m+(x-m).exp().sum(dim=1,keepdim=True).log()
print(lse)
# Hidden checks
assert t.allclose(lse,t.logsumexp(x,dim=1,keepdim=True))
```

Subtract it from the scores: the class a thousand below the best gets log-probability `-1000`, finite and usable, where the probability route gave `-inf`.

```python
logp=x-lse
print(logp)
# Hidden checks
assert logp.tolist()==[[0.,-1000.]]
```

Since `x - lse = (x - m) - log(sum of exp(x - m))`, the shifted scores `z = x - m` give the same answer in one line.

```python
z=x-m
print(z-z.exp().sum(dim=1,keepdim=True).log())
# Hidden checks
assert t.allclose(z-z.exp().sum(dim=1,keepdim=True).log(),logp)
```

## Worked example: Computing log-probabilities and entropy in log space

The problem: scores `[1, 3, 0]` and `[900, 901, 899]`. Find each row's log-sum-exp, its log-probabilities, the log of its MEAN exponential, and its entropy, all without overflow. Entropy is `-(p_1·log p_1 + … + p_c·log p_c)`, how spread out a distribution is.

The idea: shift by the row maximum and work with log-sum-exp. Map the givens: `b = 2` rows, `c = 3` classes; the second row overflows `exp`, so every step stays shifted.

The maximum per row, and the shifted scores.

```python
import torch as t
x=t.tensor([[1.,3.,0.],[900.,901.,899.]])
m=x.max(dim=1,keepdim=True)[0]
z=x-m
print(z)
# Hidden checks
assert z.tolist()==[[-2.,0.,-3.],[-1.,0.,-2.]]
```

Log-sum-exp: the maximum plus the log of the shifted sum.

```python
lse=m+z.exp().sum(dim=1,keepdim=True).log()
print(lse)
# Hidden checks
assert t.allclose(lse,t.logsumexp(x,dim=1,keepdim=True))
```

Log-probabilities: score minus log-sum-exp. Every entry is `0` or below, since every probability is `1` or below.

```python
logp=x-lse
print(logp)
# Hidden checks
assert t.allclose(logp,t.log_softmax(x,dim=1),atol=1e-3)
```

The log of the MEAN exponential differs from log-sum-exp only in dividing the sum by `c`, so `mean` replaces `sum` inside the log.

```python
lme=m+z.exp().mean(dim=1,keepdim=True).log()
print(lme)
# Hidden checks
assert t.allclose(lme,lse-t.log(t.tensor(3.)))
```

Entropy: probabilities are `logp.exp()`, never formed from the overflowing scores. Multiply by `logp`, add along the row, negate.

```python
H=-(logp.exp()*logp).sum(dim=1)
print(H)
# Hidden checks
assert t.allclose(H,-(t.softmax(x,dim=1)*t.log_softmax(x,dim=1)).sum(dim=1))
```

`exp` of the entropy reads as "how many equally likely classes this is worth": between `1` (certain) and `c` (uniform).

```python
print(H.exp())
# Hidden checks
assert ((H.exp()>=1)&(H.exp()<=3)).all()
```

Row `0` has log-sum-exp about `3.17` and row `1` about `901.41`; their entropies are about `0.52` and `0.83`, worth about `1.7` and `2.3` equally likely classes.

## Faded practice

### q1035
Return row log-normalizers, shape (b,). x: logits (b,c), finite float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    m=x.max(dim=1)[0]
    return m+(x-m[:,None]).exp().sum(dim=1).log()
```

### q1728
Return the natural-log softmax probability of every entry as a floating-point PyTorch tensor of shape `(c, b)`: column `j` holds example `j`'s log-probabilities over the `c` classes, and every result must stay finite even where the probability itself would round to zero. `x`: the unnormalised class scores (logits), a floating-point PyTorch tensor of shape `(c, b)` — rows are classes, columns are examples; the softmax of a column is proportional to `e` raised to each score and sums to one.

```python starter
import torch as t

def solve(x):
    """The natural-log class probabilities of every column."""
    pass
```

```python solution
import torch as t

def solve(x):
    """The natural-log class probabilities of every column."""
    m=x.max(dim=0,keepdim=True)[0]
    return x-m-(x-m).exp().sum(dim=0,keepdim=True).log()
```

## Solo practice

### q1039
Return p[i, 0] for each row i, where p[i] is the softmax of row i, shape (b,). x: logits (b,c), finite float.

### q1038
Return each row’s largest class probability, shape (b,). x: logits (b,c), finite float.

### q103
Softmax of a logit vector that survives entries like 1000 — shift before exponentiating.

### q1036
Return the ratio of each row's largest class probability to its smallest, shape (b,). x: logits (b,c), finite float.

### q1037
Return log probabilities without built-in log-normalization functions, shape (b,c). x: logits (b,c), finite float.

### q1080
Return the expected class index sum_k k * p[i, k] for each row i, where p[i] is the softmax of row i and classes are numbered from 0, shape (b,). x: logits (b,c), finite float.

### q1081
Return sum_k (p[i, k] - 1/c)^2 for each row i, where p[i] is the softmax of row i, shape (b,). x: logits (b,c), finite float.

### q1040
Return the entropy of each row’s distribution, shape (b,); entropy is minus the sum of probability times log probability. x: logits (b,c), finite float.

### q1041
Return log((exp(x[i,0]) + ... + exp(x[i,c-1])) / c) for each row i, shape (b,), without overflow. x: logits (b,c), finite float.

### q1082
Return effective number of equally likely classes, defined as the exponential of entropy, shape (b,). x: logits (b,c), finite float.

## Integrated practice

### q1042
Return the class probabilities after halving every score difference, shape (b,c). x: logits (b,c), finite float.

### q1043
Return the mean class distribution across the batch, shape (c,). x: logits (b,c), finite float.

### q1044
Return how much probability each row assigns to scores strictly below that row’s average, shape (b,). x: logits (b,c), finite float.

### q1690
Return the probability each row assigns to its TRUE class, shape (b,). x: logits (b,c), finite float; y: true class index per example (b,).

### q1691
Return the entropy of each row's class distribution, −Σ p·log p over the classes, computed in log space, shape (b,). x: logits (b,c), finite float.

### q1692
Return the class probabilities renormalized over the ALLOWED classes only: zero for a disallowed class, and the allowed probabilities summing to 1 per row, shape (b,c). Stay stable when a disallowed score is enormous. x: logits (b,c), finite float; keep: Boolean (c,), at least one True.

### q1693
Return the temperature-scaled class probabilities: the softmax of each row's scores divided by that row's own temperature, shape (b,c). x: logits (b,c), finite float; temp: positive temperatures (b,), one per row.

## Misconceptions

- **Subtracting the maximum changes the probabilities.** It multiplies numerator and denominator by the same factor; the ratio is unchanged.
- **Log-softmax is `log(softmax(x))`.** Mathematically yes, numerically no: the probability underflows to zero first. Compute score minus log-sum-exp instead.
- **The row maximum must be squeezed before subtracting.** `max(dim=1, keepdim=True)[0]` is `(b, 1)` and broadcasts across the row; the squeezed `(b,)` form does not line up.
- **`exp` of a large score is just a large number.** Past about `88` for float32 it is infinity, and every later step is `nan`.
