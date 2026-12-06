---
kc: einops.reduce-model
title: "einops.reduce: dropping axes with an aggregation"
supporting: [einops.pattern-language, torch.axis-reductions]
new_syntax: [einops.reduce, torch.std]
faded: [325]
guided: [328]
independent: [326, 367, 399, 402, 332, 340, 370, 1634, 1653]
integrated: [932, 1635, 1636, 1637]
---

## Concept

`einops.reduce` reads a pattern the way `einops.rearrange` does, with one
new rule: **a name you leave off the right side of the arrow is dropped,
and the numbers along it are combined into one.** The third argument says
how to combine them: `'mean'`, `'max'`, `'min'`, `'sum'` or `'prod'`.

So `einops.reduce(x, 'h w -> w', 'mean')` drops `h`. The rows are averaged
together and each column is left with one number.

Press Play to watch it happen one output number at a time:

```figure einops-console reduce-model
Interactive figure: step through 'h w -> w', 'h w -> h 1' and
'b c h w -> b'; each step gathers the numbers one output cell reduces.
```

## Worked example

The same table as the figure: 2 rows, 3 columns. We want the mean of each
column.

```python
import torch as t
import einops

x = t.tensor([[0., 1., 2.],
              [3., 4., 5.]])
col_mean = einops.reduce(x, 'h w -> w', 'mean')
print(col_mean)
# Hidden checks
assert col_mean.tolist() == [1.5, 2.5, 3.5]
assert col_mean.tolist() == x.mean(dim=0).tolist()
```

`w` is the name we keep, so it is the only name on the right. `h` is left
out, so the two rows are combined: 1.5 is the mean of 0 and 3, 2.5 of 1
and 4, 3.5 of 2 and 5. Plain PyTorch writes this as `x.mean(dim=0)`, where
you pick the axis by its position. Here the pattern shows by name which
axis goes and which stays.

Now subtract each row's largest number from that row. Write `1` where the
dropped name was, and the axis is kept at length 1:

```python
import torch as t
import einops

x = t.tensor([[0., 1., 2.],
              [3., 4., 5.]])
row_max = einops.reduce(x, 'h w -> h 1', 'max')
print(row_max.shape)
print(x - row_max)
# Hidden checks
assert row_max.shape == (2, 1)
assert (x - row_max).tolist() == [[-2., -1., 0.], [-2., -1., 0.]]
```

The shape `(2, 1)` puts one number beside each row, so the subtraction
lines up. `'h w -> h'` gives the same two numbers with shape `(2,)`, which
PyTorch would try to match against the 3 columns and fail. This is how
einops writes `keepdim=True`.

## Faded practice

### q325
Each image of a channels-first batch → one scalar mean.

```python starter
import torch as t
import einops

def solve(arr):
    """(b, c, h, w) -> (b,): mean over channels and pixels."""
    return einops._____(arr, '_____', 'mean')
```

```python solution
import torch as t
import einops

def solve(arr):
    """(b, c, h, w) -> (b,): mean over channels and pixels."""
    return einops.reduce(arr, 'b c h w -> b', 'mean')
```

## Guided practice

### q328
1. (h, w, c) image, average over the HEIGHT axis only → (w, c).
2. One name disappears from the pattern; the aggregation string says how.
3. `einops.reduce(img, 'h w c -> w c', 'mean')`.

## Independent practice

From the drill bank: q326 (max over channels of a channels-last batch),
q367 (per-channel spatial means → (b, c)), q399 (grayscale with trailing
singleton — the '-> b h w 1' form), q402 (per-column max keeping the height
axis as a singleton — '() w c' or '1 w c'), q332 (row maxima with BOTH other
axes as singletons — read the required output shape carefully).

Also from the bank: q340 (centre each (batch, channel) map by its OWN mean
— reduce to 'b c 1 1' so it broadcasts back), q370 (centre each channel
across the WHOLE batch — '1 c 1 1', BatchNorm-style; contrast with q340).

### q1634
Drop the batch axis from the pattern; name the aggregation.

### q1653
A callable aggregation: drop the sample axis, hand reduce the function.

## Integrated practice

### q932
day-of-week means

### q1635
Keep the singleton so the reduced result broadcasts back over the input.

### q1636
Two reductions; the first also permutes the survivors.

### q1637
The aggregation argument accepts a callable; the week is a factored axis.

## Misconceptions

- **"A mean is a sum you divide afterwards."** `'mean'` already divides.
  There is nothing left to do to the result.
- **"`'h w -> h'` and `'h w -> h 1'` are the same."** Same numbers,
  different shapes: `(h,)` against `(h, 1)`. Empty parentheses also mean a
  kept axis: `'h w -> () w'` is `'h w -> 1 w'`.
- **"The names that stay must keep their order."** They can move:
  `'b c h w -> c b'` is allowed.
- **"The third argument has to be one of the five strings."** It can be a
  function that takes a tensor and a `dim`.
  `einops.reduce(x, '(w d) -> w', t.std, d=7)` reads daily numbers as weeks
  of 7 days and gives one standard deviation for each week.
