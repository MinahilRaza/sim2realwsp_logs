HYPOTHESIS: the pot's initial pose or geometry differs in the target environment. Pot position differs by up to 1.4 cm and handle positions by up to 2.8 cm at step 0, while arm states and pot rotation are identical.

Arm states and pot orientation match exactly at step 0, but the pot and handle positions do not. The handle offsets are about twice the pot offset, which suggests a scaled pot (handles farther apart, different height) or a pot-position offset combined with something else. I'll print the per-component differences (x, y, z) for pot_pos, handle0, handle1 and the handle separation. That will separate a constant shift (an observation offset, or the pot placed elsewhere) from a geometry change (larger/smaller pot, different handle spacing or height). A constant vector difference across seeds would point to a position offset. A difference that rotates with the pot yaw would point to a geometry change.

```python
for e,s in enumerate(seeds_tg):
    i=idx[int(s)]
    a=O_tg[e,0]; b=O_tr[i,0]
    sep_a = np.linalg.norm(a[10:13]-a[7:10]); sep_b=np.linalg.norm(b[10:13]-b[7:10])
    print(int(s), 'pot', (a[0:3]-b[0:3]).round(4), 'h0', (a[7:10]-b[7:10]).round(4), 'h1', (a[10:13]-b[10:13]).round(4),
          'sep', round(sep_a,4), round(sep_b,4), 'potz', round(a[2],4), round(b[2],4), 'h0z', round(a[9],4), round(b[9],4))
```