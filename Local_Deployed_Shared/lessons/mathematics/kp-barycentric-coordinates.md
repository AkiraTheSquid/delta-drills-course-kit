---
kc: math.barycentric-coordinates
kind: math
title: Triangle coordinates and ray–triangle systems
supporting: [math.intersection-systems, math.singular-systems, math.linear-combinations]
new_syntax: []
previews: []
concepts: [weights, three-unknowns]
faded: [50018, 50019, 50118, 50022, 50023]
guided: []
independent: [50020, 50024, 50178, 50179, 50180, 50181, 50182, 50183]
integrated: [50021, 50025]
---

## Concept: Three weights, one triangle

This lesson builds on linear combinations and coordinates. Here the vectors are triangle edges, and extra bounds restrict their coefficients.

For a nondegenerate triangle with vertices $A$, $B$, $C$, begin at $A$ and combine two edges. Expanding regroups the same point as a weighted sum of vertices:
$$P=A+u(B-A)+v(C-A)=(1-u-v)A+uB+vC.$$
These three vertex weights are the **barycentric coordinates** of $P$. They add to one.

The point belongs to the filled triangle exactly when all three weights are nonnegative:
$$u\ge0,\qquad v\ge0,\qquad u+v\le1.$$
Separate bounds $0\le u\le1$ and $0\le v\le1$ admit the whole parallelogram. The sum bound cuts away the half beyond edge $BC$.

Boundaries count: $u=0$ is edge $AC$, $v=0$ is edge $AB$, and $u+v=1$ is edge $BC$, provided the other weights are nonnegative. Vertices are special boundary cases. For a triangle in 3D, the weights describe points of its plane, not every point in space.

```figure barycentric
Interactive figure (in the app): click or drag P around triangle ABC to read u, v and the three weights; the dashed parallelogram is what the separate bounds on u and v allow.
```

With $u=v=0.6$ the weight on $A$ is $1-1.2=-0.2$:

```python
import torch as t

u = 0.6
v = 0.6

weights = t.tensor([1 - u - v, u, v])
inside = (weights >= 0).all()
print(weights)
print(inside)
# Hidden checks
assert not inside
assert _delta_output == 'tensor([-0.2000,  0.6000,  0.6000])\ntensor(False)\n'
```

## Worked example

Take $A=(2,0,0)$, $B=(2,6,0)$, $C=(2,0,3)$ and $u=v=\tfrac13$. Is the point inside, and where is it?

**On paper.** The weights are $(1-u-v,\,u,\,v)=(\tfrac13,\tfrac13,\tfrac13)$, all nonnegative, so the point is inside. Build it from the edges:
$$P=\begin{pmatrix}2\\0\\0\end{pmatrix}+\tfrac13\begin{pmatrix}0\\6\\0\end{pmatrix}+\tfrac13\begin{pmatrix}0\\0\\3\end{pmatrix}=\begin{pmatrix}2\\2\\1\end{pmatrix}.$$
Check with the vertex form: $\tfrac13(A+B+C)=\tfrac13(6,6,3)=(2,2,1)$.

**In code.** The same edge combination.

```python
import torch as t

a = t.tensor([2.0, 0.0, 0.0])
b = t.tensor([2.0, 6.0, 0.0])
c = t.tensor([2.0, 0.0, 3.0])
u = 1 / 3
v = 1 / 3

point = a + u * (b - a) + v * (c - a)
print(point)
# Hidden checks
assert t.allclose(point, t.tensor([2.0, 2.0, 1.0]))
assert _delta_output == 'tensor([2., 2., 1.])\n'
```

## Faded practice

### q50018
Expanding P = A + 0.2(B − A) + 0.3(C − A) and grouping by vertex gives P = c·A + (…)·B + (…)·C. What is c, the weight on A?

### q50019
For a nondegenerate triangle, u = 0.8, v = 0.4. Where is A + u(B − A) + v(C − A)?

### q50118
ABC is a nondegenerate triangle and P = A + 0.6(B − A) + 0.5(C − A). Is P inside the filled triangle?

## Concept: Match a ray point to a triangle point

A ray starts at a point in 3D space and heads off in one direction. Does it hit a given triangle, and if so, where? A renderer asks this for every pixel and every triangle in the scene. Start with the picture: drag it to turn the view, and move the sliders.

```figure ray-triangle
Interactive figure (in the app): the ray from O along D and the triangle A = (2, 0, 0), B = (2, 2, 0), C = (2, 0, 2) in 3D. Drag to turn the view; sliders move O and D. The dot where the ray's line crosses the plane is filled green for a hit and hollow red for a miss.
```

The ray starts at its **origin** $O$, the dot labelled O. It moves along its **direction** $D$, the arrow labelled D. The solid line is everywhere the ray reaches. The triangle has corners $A$, $B$, $C$, and the dashed square around it is a patch of its flat **plane**, the whole flat surface the triangle lies in.

The large dot marks where the ray's line crosses that plane. Filled green is a hit; hollow red is a miss. Try three changes:

- Set $D$'s $x$ slider to $-1$. The ray now points away from the triangle. The line still crosses the plane, but on the dashed part behind $O$, so the dot turns red. [Show me](#fig:raytri:behind)
- Set $D$'s $x$ back to $1$ and $O$'s $y$ to $2$. The crossing is in front of $O$ but beside the triangle: red again. [Show me](#fig:raytri:outside)
- Set $D$'s $x$ to $0$ and its $y$ to $1$. Now $D$ runs alongside the plane and the line never crosses it, so there is no dot at all. [Show me](#fig:raytri:parallel)

[↺ Back to the start](#fig:raytri:start)

The rest of this page works out how to find that dot from the numbers alone.

**The ray as a formula.** Travelling $s$ steps of $D$ from $O$ reaches the point $O+sD$. The ray only goes forward, so $s\ge0$. The dashed part of the line is $s<0$. Drag the point:

```figure ray-steps
Interactive figure (in the app): drag a point along the ray from O, or move the s slider from −1 to 4.2. It sits at O + sD: O + D at s = 1, O + 2D at s = 2. Behind O, where s < 0, the line is dashed and the point turns hollow red.
```

**The triangle as a formula.** As on the previous page, start at $A$, add $u$ of edge $B-A$, then add $v$ of edge $C-A$. That reaches the point $A+u(B-A)+v(C-A)$. Drag $P$:

```figure tri-walk
Interactive figure (in the app): drag P around triangle ABC, or move the u and v sliders. An arrow u(B − A) runs along edge AB; from its tip, an arrow v(C − A) runs parallel to edge AC and ends at P. The line under it says whether P is inside: u ≥ 0, v ≥ 0, u + v ≤ 1.
```

**A hit is a point on both.** At a hit, the two formulas give the same point. $O$, $D$, $A$, $B$, $C$ are given; $s$, $u$, $v$ are what we want. To solve, put the unknown terms on one side and the known points on the other. The term that moves first is in $\ink{warn}{\text{this colour}}$, the second in $\ink{info}{\text{this one}}$:

$$\begin{aligned} O+\ink{warn}{sD} &= \ink{info}{A}+u(B-A)+v(C-A) && \ink{note}{\text{a hit: the two points are equal}} \\ O &= \ink{warn}{-sD}+\ink{info}{A}+u(B-A)+v(C-A) && \ink{note}{\text{subtract }}\ink{warn}{sD}\ink{note}{\text{ from both sides}} \\ O\ink{info}{-A} &= \ink{warn}{-sD}+u(B-A)+v(C-A) && \ink{note}{\text{subtract }}\ink{info}{A}\ink{note}{\text{ from both sides}} \\ \ink{warn}{-sD}+u(B-A)+v(C-A) &= O\ink{info}{-A} && \ink{note}{\text{swap sides: unknowns on the left}} \end{aligned}$$

Every term is a 3D vector, so the last line is three equations, one each for $x$, $y$ and $z$. Three equations fit three unknowns. The left side is $s$ times one vector, plus $u$ times another, plus $v$ times a third. That is a matrix with those three vectors as its columns, times the vector $(s,u,v)$:
$$\begin{pmatrix}\ink{warn}{-D} & B-A & C-A\end{pmatrix}\begin{pmatrix}s\\u\\v\end{pmatrix}=O\ink{info}{-A}.$$
The first column is $\ink{warn}{-D}$, not $D$, because $\ink{warn}{sD}$ crossed the equals sign. Write $D$ there and the solve returns $-s$ instead of $s$, so a hit in front of the ray looks like one behind it.

The solution is the dot in the picture: the point where the ray's line crosses the triangle's plane. It is a hit only if it passes two checks. It must be in front of the origin, $s\ge0$; flipping $D$ broke this one. It must be inside the triangle: $u\ge0$, $v\ge0$ and $u+v\le1$, the bounds from the previous page; moving $O$ sideways broke this one.

If $D$ runs parallel to the triangle's plane, the matrix is singular, and that is the missing dot. The ray either misses the plane or slides along it, so there is no single crossing point. Treat that as a miss.

Here is the matrix for $D=(1,0,0)$, $A=(2,0,0)$, $B=(2,2,0)$, $C=(2,0,2)$. Stacking with `dim=1` makes each vector a column. PyTorch prints the negated zeros in $-D$ as `-0.`; they equal $0$.

```python
import torch as t

d = t.tensor([1.0, 0.0, 0.0])
a = t.tensor([2.0, 0.0, 0.0])
b = t.tensor([2.0, 2.0, 0.0])
c = t.tensor([2.0, 0.0, 2.0])

matrix = t.stack([-d, b - a, c - a], dim=1)
print(matrix)
# Hidden checks
assert matrix.tolist() == [[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
assert _delta_output == 'tensor([[-1.,  0.,  0.],\n        [-0.,  2.,  0.],\n        [-0.,  0.,  2.]])\n'
```

## Worked example

Does the ray from $O=(0,\tfrac12,\tfrac12)$ with $D=(1,0,0)$ hit the triangle $A=(2,0,0)$, $B=(2,2,0)$, $C=(2,0,2)$? This is where the picture at the top starts.

**On paper.** The columns and right-hand side:
$$-D=\begin{pmatrix}-1\\0\\0\end{pmatrix},\quad B-A=\begin{pmatrix}0\\2\\0\end{pmatrix},\quad C-A=\begin{pmatrix}0\\0\\2\end{pmatrix},\quad O-A=\begin{pmatrix}-2\\\tfrac12\\\tfrac12\end{pmatrix}.$$
Each row of the matrix has only one nonzero entry, so each row is an equation in one unknown:
$$\begin{pmatrix}-1&0&0\\0&2&0\\0&0&2\end{pmatrix}\begin{pmatrix}s\\u\\v\end{pmatrix}=\begin{pmatrix}-2\\\tfrac12\\\tfrac12\end{pmatrix}\quad\Longrightarrow\quad\begin{aligned}-s&=-2\\2u&=\tfrac12\\2v&=\tfrac12\end{aligned}\quad\Longrightarrow\quad s=2,\;u=\tfrac14,\;v=\tfrac14.$$
All checks pass: $s\ge0$, $u,v\ge0$, and $u+v=\tfrac12\le1$. The hit point is
$$O+2D=\begin{pmatrix}0\\\tfrac12\\\tfrac12\end{pmatrix}+2\begin{pmatrix}1\\0\\0\end{pmatrix}=\begin{pmatrix}2\\\tfrac12\\\tfrac12\end{pmatrix}.$$

**In code.** Put the columns side by side, solve for $(s,u,v)$, then the hit point and the four checks.

```python
import torch as t

o = t.tensor([0.0, 0.5, 0.5])
d = t.tensor([1.0, 0.0, 0.0])
a = t.tensor([2.0, 0.0, 0.0])
b = t.tensor([2.0, 2.0, 0.0])
c = t.tensor([2.0, 0.0, 2.0])

matrix = t.stack([-d, b - a, c - a], dim=1)
solution = t.linalg.solve(matrix, o - a)
s = solution[0]
u = solution[1]
v = solution[2]
print(solution)

point = o + s * d
hit = (s >= 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
print(point)
print(hit)
# Hidden checks
assert t.allclose(solution, t.tensor([2.0, 0.25, 0.25]))
assert t.allclose(point, t.tensor([2.0, 0.5, 0.5]))
assert hit
assert _delta_output == 'tensor([2.0000, 0.2500, 0.2500])\ntensor([2.0000, 0.5000, 0.5000])\ntensor(True)\n'
```

## Faded practice

### q50022
With unknowns [s, u, v] and right-hand side O − A, which columns describe ray–triangle equality?

### q50023
A nonsingular ray–triangle system gives [s, u, v] = [2, 0.7, 0.6]. Does it hit the filled triangle?

## Solo practice

### q50020
Which triangle boundary contains u = 0.25, v = 0.75?

### q50024
A nonsingular ray–triangle system gives [s, u, v] = [0, 0, 1]. With boundaries included, what results?

### q50178
P = A + 0.1(B − A) + 0.6(C − A). Grouping by vertex gives P = c·A + (…)·B + (…)·C. What is c, the weight on A?

### q50179
For a nondegenerate triangle ABC, u = 0.5 and v = 0.5. Where is A + u(B − A) + v(C − A)?

### q50180
For a nondegenerate triangle ABC, u = −0.1 and v = 0.4. Is A + u(B − A) + v(C − A) in the filled triangle?

### q50181
A = (0, 0), B = (4, 0), C = (0, 2). Which point has u = 0.5, v = 0.25?

### q50182
A = (0, 0), B = (2, 0), C = (0, 2), and P = (0.5, 1). Which [u, v] gives P = A + u(B − A) + v(C − A)?

### q50183
A nonsingular ray–triangle system gives [s, u, v] = [3, 0.2, 0.3]. With boundaries included, what results?

## Integrated practice

### q50021
A = (1, 0, 0), B = (1, 8, 0), C = (1, 0, 4). Which point has u = 0.25, v = 0.5?

### q50025
O = (1, 1, 1), D = (2, 0, 0), A = (5, 0, 0), B = (5, 4, 0), C = (5, 0, 4). Which [s, u, v] is correct?
