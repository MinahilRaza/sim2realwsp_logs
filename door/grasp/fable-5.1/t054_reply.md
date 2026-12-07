HYPOTHESIS: the target door has a restoring/closing tendency or more resistance at larger opening that the policy's pull does not overcome once the fingers (fully open) lose the handle; the latch itself is unchanged (release at 0.99 rad in both).

The latch releases at the same handle angle (0.99 rad) in both environments, so the latch mechanics are unchanged. In the target, 8% of quasi-static steps with the door open show the door closing, never in training. I'll inspect target ep 1 around the maximum opening (t=230–320): hinge, handle angle, hand position relative to the handle, the hand's own displacement, the commanded joint actions and gripper, to see whether the door closes while the hand still moves in the opening direction (slip/loss of contact) or because the hand stops pulling.

```python
i=1
print(" t | hz   hq   | dx dy dz (handle-eef) | eef x y z | a7 g | |a0:7|")
for t in range(225,330,5):
    o=O_tg[i,t]; a=A_tg[i,t]
    print(f"{t:3d} | {o[6]:.3f} {o[13]:.3f} | {o[10]:+.3f} {o[11]:+.3f} {o[12]:+.3f} | {o[49]:.3f} {o[50]:.3f} {o[51]:.3f} | {a[7]:+.2f} {o[60]:.4f} | {np.abs(a[:7]).mean():.2f}")
print("train ep1 for comparison")
for t in range(225,330,15):
    o=O_tr[i,t]; a=A_tr[i,t]
    print(f"{t:3d} | {o[6]:.3f} {o[13]:.3f} | {o[10]:+.3f} {o[11]:+.3f} {o[12]:+.3f} | {o[49]:.3f} {o[50]:.3f} {o[51]:.3f} | {a[7]:+.2f} {o[60]:.4f} | {np.abs(a[:7]).mean():.2f}")
```