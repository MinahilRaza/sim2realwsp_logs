HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's close/plunge onset is a smooth ramp (gripper pre-clip output rising from −0.9 to 0 over ~15 steps, j6 output falling to 0) driven by horizontal alignment and arm configuration rather than by the hand-carton height, so it fires at the same time/height for the shorter carton and the fingers close around its top edge.

The pre-clip traces show the switch at step ~95 is a slow ramp identical in both environments (grip output crosses zero at 95 vs 94) while rel z differs by 0.0185 — so rel z is not the ramp driver. To identify the driver I will do a trajectory ablation on seed 1 (train): for each input group, replace its values during steps 80-100 by its value at step 80 (frozen) and recompute the pre-clip gripper and j6 outputs; the group(s) whose freezing flattens the ramp are the ones that time the close. If the driver is the horizontal relative position (alignment), a fix must act downstream of alignment (e.g. delaying the close relative to the alignment ramp, or lowering the hand during the approach).

```python
o = TR['obs'][1]; seg = o[80:104].copy()
_,_,_,_,_,base = policy_forward(W, seg)
print('baseline grip pre:', ' '.join(f'{v:5.2f}' for v in base[:,7]))
print('baseline j6 pre  :', ' '.join(f'{v:5.2f}' for v in base[:,5]))
print('baseline j4 pre  :', ' '.join(f'{v:5.2f}' for v in base[:,3]))
for g, idx in groups.items():
    segf = seg.copy(); segf[:, idx] = seg[0, idx]
    _,_,_,_,_,outf = policy_forward(W, segf)
    print(f'freeze {g:18s} grip:', ' '.join(f'{v:5.2f}' for v in outf[:,7]), ' | j6 end', f'{outf[-9,5]:5.2f}', ' j4 end', f'{outf[-9,3]:5.2f}')
```