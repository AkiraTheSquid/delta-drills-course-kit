---
kc: tensor.classifier-evaluation
title: Accuracy and cross-entropy
new_syntax: []
concepts: [accuracy, cross-entropy]
supporting: ['tensor.stable-probabilities', 'tensor.indexed-selection', 'torch.argmin-argmax', 'torch.boolean-masking', 'torch.dtype-astype']
previews: []
faded: [1045, 1046, 1047, 1048]
guided: []
independent: [1049, 1052, 1051, 1053, 1083, 1050, 1054, 1084, 1085]
integrated: [1055, 1056, 1057, 1694, 1695, 1696, 1697]
---

## Concept: Predictions and labels meet example by example

A classifier emits one row of scores per example, one score per class: shape `(b, c)`. To grade it we need, for each example, one prediction to set against one label. Every question in this lesson is answered per example first and reduced last.

The prediction for an example is the class with the largest score in its row. `x.argmax(dim=1)` reduces the class axis and returns one index per example, shape `(b,)`. When two classes tie for the largest score, `argmax` returns the first; that is a convention, not a fact about the model.

```python
import torch as t
x=t.tensor([[2.,5.],[4.,1.],[3.,3.]])
pred=x.argmax(dim=1)
print(pred)
# Hidden checks
assert pred.tolist()==[1,0,0]
```

The labels `y` are also `(b,)` integers, so `pred == y` lines each example up with its own label and gives one Boolean per example.

```python
y=t.tensor([1,1,1])
hits=pred==y
print(hits)
# Hidden checks
assert hits.tolist()==[True,False,False]
```

Counting the correct examples is a sum of Booleans: each `True` counts `1`. Accuracy is the FRACTION correct, a mean, and a Boolean tensor has no mean; `to(t.float32)` turns `True` into `1.` and `False` into `0.` first.

```python
print(hits.sum())
print(hits.to(t.float32).mean())
# Hidden checks
assert hits.sum().item()==1
assert t.allclose(hits.to(t.float32).mean(),t.tensor(1/3))
```

The examples that were missed are the positions where `hits` is `False`. `~hits` flips every Boolean, and a Boolean mask on `t.arange(b)` keeps the positions where the mask is `True`.

```python
print(t.arange(3)[~hits])
# Hidden checks
assert t.arange(3)[~hits].tolist()==[1,2]
```

How many examples carry each label is a question about `y` alone. Compare `y` as a column with every class number `0, …, c-1` as a row: a `(b, c)` table with one `True` per example. Summing down `dim=0` counts each class.

```python
print((y[:,None]==t.arange(2)).sum(dim=0))
# Hidden checks
assert (y[:,None]==t.arange(2)).sum(dim=0).tolist()==[0,3]
```

## Worked example: Scoring a batch of predictions against its labels

The problem: four examples, three classes, labels `y = [0, 2, 2, 0]`. Find each prediction, which examples were right, how many and what fraction, the positions of the misses, and how many examples carry each label.

The idea that applies: predict per row with `argmax`, compare per example, reduce last. Map the givens: `b = 4` rows, `c = 3` classes, so the predictions and the hits are `(4,)` and the label counts are `(3,)`.

The predictions. Row `1` has a tie between classes `1` and `2`; `argmax` takes class `1`.

```python
import torch as t
x=t.tensor([[4.,1.,0.],[0.,2.,2.],
            [1.,1.,5.],[2.,6.,1.]])
y=t.tensor([0,2,2,0])
pred=x.argmax(dim=1)
print(pred)
# Hidden checks
assert pred.tolist()==[0,1,2,1]
```

Each prediction against its own label.

```python
hits=pred==y
print(hits)
# Hidden checks
assert hits.tolist()==[True,False,True,False]
```

Two correct out of four: a count of `2` and an accuracy of `0.5`.

```python
print(hits.sum())
print(hits.to(t.float32).mean())
# Hidden checks
assert hits.sum().item()==2
assert hits.to(t.float32).mean().item()==.5
```

The misses are examples `1` and `3`.

```python
print(t.arange(4)[~hits])
# Hidden checks
assert t.arange(4)[~hits].tolist()==[1,3]
```

Label counts, one per class `0, 1, 2`. Class `1` is never a label, so its count is `0`; the number of classes comes from the score matrix, `x.shape[1]`, not from the labels.

```python
c=x.shape[1]
print((y[:,None]==t.arange(c)).sum(dim=0))
# Hidden checks
assert (y[:,None]==t.arange(c)).sum(dim=0).tolist()==[2,0,2]
```

The model is right on examples `0` and `2`, accuracy `0.5`; the labels split `2, 0, 2` across the three classes.

## Faded practice

### q1045
Return predicted class indices, shape (b,); ties choose first. x: logits (b,c), finite float.

```python starter
import torch as t

def solve(x):
    pass
```

```python solution
import torch as t

def solve(x):
    return x.argmax(dim=1)
```

### q1046
Return which examples were classified correctly, shape (b,). x: logits (b,c), finite float; y: true class index per example (b,).

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    return x.argmax(dim=1)==y
```

## Concept: Loss asks how much belief reached the true class

Accuracy is blind to confidence: a prediction that was barely right and one that was certain count the same. Cross-entropy measures the probability the model gave the TRUE class, on a log scale, negated: `-log p[true]`. A confident right answer has `p[true]` near `1` and loss near `0`; a confident wrong one has `p[true]` near `0` and a large loss.

Step one is the log-probabilities of every row, computed the stable way from the previous lesson: shift by the row maximum, then subtract the log-sum-exp.

```python
import torch as t
x=t.tensor([[0.,0.],[0.,-9.]])
y=t.tensor([0,1])
z=x-x.max(dim=1,keepdim=True)[0]
l=z-z.exp().sum(dim=1,keepdim=True).log()
print(l)
# Hidden checks
assert t.allclose(l,t.log_softmax(x,dim=1))
```

Step two picks each example's true-class entry with paired indexing, `l[t.arange(b), y]`, and negates it. One loss per example, shape `(b,)`.

```python
loss=-l[t.arange(2),y]
print(loss)
# Hidden checks
assert t.allclose(loss,t.nn.functional.cross_entropy(x,y,reduction="none"))
```

The reduction is a separate, last decision: the mean over the batch for training. Combining batches of unequal size needs the summed loss divided by the total count, because averaging per-batch means lets a small batch count as much as a large one.

```python
print(loss.mean())
print(loss.sum()/len(y))
# Hidden checks
assert t.allclose(loss.mean(),loss.sum()/2)
```

A yardstick: a model that knows nothing gives every one of the `c` classes probability `1/c`, so its loss on every example is `-log(1/c) = log(c)`. A loss above `log(c)` is worse than guessing.

```python
u=t.zeros(1,3)
print(-t.log_softmax(u,dim=1)[0,0])
print(t.tensor(3.).log())
# Hidden checks
assert t.allclose(-t.log_softmax(u,dim=1)[0,0],t.tensor(3.).log())
```

## Worked example: Computing each example's cross-entropy and reading it

The problem: the same four examples, `x` with labels `y = [0, 2, 2, 0]`. Find each example's log-probability and probability of its true class, its cross-entropy, the mean loss, how far each true-class score falls below its row's best, the summed loss on the examples it got right, and each loss measured against guessing.

The idea: log-probabilities per row, paired pick of the true class, negate, reduce last. Map the givens: `b = 4`, `c = 3`, so every per-example answer is `(4,)` and the guessing loss is `log(3)`.

Log-probabilities of every row, the stable way.

```python
import torch as t
x=t.tensor([[4.,1.,0.],[0.,2.,2.],
            [1.,1.,5.],[2.,6.,1.]])
y=t.tensor([0,2,2,0])
z=x-x.max(dim=1,keepdim=True)[0]
l=z-z.exp().sum(dim=1,keepdim=True).log()
print(l)
# Hidden checks
assert t.allclose(l,t.log_softmax(x,dim=1))
```

Each example's own true-class entry, then its probability. Example `3` gave its label under `2%`.

```python
tl=l[t.arange(4),y]
print(tl)
print(tl.exp())
# Hidden checks
assert t.allclose(tl.exp(),t.tensor([.9362,.4683,.9647,.0179]),atol=1e-4)
```

Negate for the losses, then take the mean.

```python
loss=-tl
print(loss)
print(loss.mean())
# Hidden checks
assert t.allclose(loss.mean(),t.tensor(1.2213),atol=1e-4)
```

The gap of each true-class score below its row's best needs no probabilities: the row maximum minus the paired pick from `x`. Example `1` has gap `0` yet was missed: its true class tied for the best and lost the tie.

```python
gap=x.max(dim=1)[0]-x[t.arange(4),y]
print(gap)
# Hidden checks
assert gap.tolist()==[0.,0.,0.,4.]
```

The summed loss on the correct examples: the hits from the last example as a mask on `loss`.

```python
hits=x.argmax(dim=1)==y
print(loss[hits].sum())
# Hidden checks
assert t.allclose(loss[hits].sum(),t.tensor(.1019),atol=1e-4)
```

Against guessing: subtract `log(3)` from every loss. Only example `3` is worse than a uniform guess.

```python
print(loss-t.tensor(3.).log())
# Hidden checks
assert ((loss-t.tensor(3.).log())>0).tolist()==[False,False,False,True]
```

The losses are about `0.066, 0.759, 0.036, 4.025`, mean `1.221`; the two correct examples together cost only `0.102`, and example `3` alone is worse than guessing.

## Faded practice

### q1047
Return accuracy as a scalar tensor. x: logits (b,c), finite float; y: true class index per example (b,).

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    return (x.argmax(dim=1)==y).to(t.float32).mean()
```

### q1048
Return per-example cross entropy, shape (b,), without a built-in loss function. x: logits (b,c), finite float; y: true class index per example (b,).

```python starter
import torch as t

def solve(x,y):
    pass
```

```python solution
import torch as t

def solve(x,y):
    z=x-x.max(dim=1,keepdim=True)[0]
    l=z-z.exp().sum(dim=1,keepdim=True).log()
    loss=-l[t.arange(len(y)),y]
    return loss
```

## Solo practice

### q1049
Return how many examples were predicted correctly, as a scalar tensor. The predicted class of row i is the index of its largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

### q1052
Return, for each example i, the largest score in row i minus x[i, y[i]], shape (b,). x: logits (b,c), finite float; y: true class index per example (b,).

### q1051
Return log p[i, y[i]] for each example i, where p[i] is the softmax of row i, shape (b,). x: logits (b,c), finite float; y: true class index per example (b,).

### q1053
Return the positions i, in increasing order, where the predicted class differs from y[i], as a 1-D integer tensor. The predicted class of row i is the index of its largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

### q1083
Return how many examples have true class k, for each k = 0, ..., c-1, shape (c,). x: logits (b,c), finite float; y: true class index per example (b,).

### q1050
Return the mean over examples of -log p[i, y[i]], where p[i] is the softmax of row i, as a scalar tensor, without a built-in loss function. x: logits (b,c), finite float; y: true class index per example (b,).

### q1054
Return p[i, y[i]] for each example i, where p[i] is the softmax of row i, shape (b,). x: logits (b,c), finite float; y: true class index per example (b,).

### q1084
Return the sum of -log p[i, y[i]] over the correctly predicted examples i, where p[i] is the softmax of row i, as a scalar tensor; 0 if none. The predicted class of row i is the index of its largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

### q1085
Return each example's cross entropy -log p[i, y[i]] minus log(c), the loss of a model that gives every class probability 1/c, shape (b,). p[i] is the softmax of row i. x: logits (b,c), finite float; y: true class index per example (b,).

## Integrated practice

### q1055
Return the summed loss on misclassified examples, as a scalar tensor; return zero when none were missed. x: logits (b,c), finite float; y: true class index per example (b,).

### q1056
Return accuracy weighted by prediction confidence: sum maximum class probabilities on correct predictions divided by their sum on all examples. x: logits (b,c), finite float; y: true class index per example (b,).

### q1057
Return the index of the example with largest cross entropy, as a scalar integer tensor; ties choose first. x: logits (b,c), finite float; y: true class index per example (b,).

### q1694
Return the per-class accuracy: for each class index k, the fraction of examples whose label is k that were predicted as k, shape (c,); a class with no examples scores 0. The predicted class is the index of the row's largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

### q1695
Return the mean cross entropy over the examples the model classified correctly and over those it got wrong, as a (2,) tensor [mean over correct, mean over wrong]; a group with no examples contributes 0. The predicted class is the index of the row's largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

### q1696
Return the top-2 accuracy: the fraction of examples whose true class is beaten by at most ONE other class in its row (a class tied with the true class does not beat it), as a scalar tensor. x: logits (b,c) with c ≥ 2, finite float; y: true class index per example (b,).

### q1697
Return the confusion matrix, shape (c,c), int64: entry [i,j] counts the examples whose true class is i and whose predicted class is j, the predicted class being the index of the row's largest score (ties: the smaller index). x: logits (b,c), finite float; y: true class index per example (b,).

## Misconceptions

- **Accuracy is the mean of the scores.** It is the mean of per-example correctness; scores never enter except through `argmax`.
- **A Boolean tensor can be averaged directly.** It must be converted to float first.
- **Cross-entropy is `-log` of the predicted class's probability.** It is `-log` of the *true* class's probability; a wrong prediction is penalized through the belief it failed to give the label.
- **Combine batches by averaging their accuracies.** Sum the correct counts and divide by the total number of examples, or small batches are over-weighted.
