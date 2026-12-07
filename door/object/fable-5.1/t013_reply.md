HYPOTHESIS: the target handle has a restoring spring; the policy, trained where the handle stays down once turned, lets its hand slide off the lever (drifting forward and down, fingers slowly closing on nothing) before the handle reaches the 1.57 rad limit, so the handle springs back and the door re-latches.

The lever geometry is now clear: the handle site sits ~11 cm out along a lever that swings about the door-normal axis (site drops 12.5 cm in z over the 90° turn); in training the eef holds a stable offset to the site (y +0.019, z -0.013) with fingers wide open (0.04) throughout the turn, while in the target the eef drifts forward and downward (y 0.025 → 0.052, z -0.015 → -0.033) and the fingers slowly close until the lever is no longer between them, at which point the handle returns. In the two target successes the handle did reach 1.57 and stayed there. I will now examine those two successes (ep1, ep19) in the pull phase to see what keeps the handle at 1.57 (grip position, finger gap, hinge), and compare the actions the policy outputs at matched handle angles in target vs training to find which action components (joints, gripper) differ.

```python
for e in [19,1]:
    print(f"TARGET ep{e} (success): t hq hinge eef-handle(xyz) grip a7")
    for t in list(range(120,320,20))+[400,499]:
        o=o_tg[e,t]; print(t, f"{o[13]:.2f} {o[6]:.2f}", (-o[10:13]).round(3), f"{o[60]:.3f} {a_tg[e,t,7]:+.2f}")
# actions at matched handle angles: compare joint actions train vs target in the turning phase (hq 0.3-0.9, hinge<0.05)
def act_by_phase(o,a,lo,hi):
    m=(o[:,:,13]>lo)&(o[:,:,13]<hi)&(o[:,:,6]<0.05); return a[m].mean(0), a[m].std(0), m.sum()
for lo,hi in [(0.0,0.3),(0.3,0.6),(0.6,0.9),(0.9,1.3)]:
    mt,st,nt=act_by_phase(o_tr,a_tr,lo,hi); mg,sg,ng=act_by_phase(o_tg,a_tg,lo,hi)
    print(f"hq in [{lo},{hi}) n_tr={nt} n_tg={ng}\n  train mean action {mt.round(2)}\n  target mean action {mg.round(2)}")
```