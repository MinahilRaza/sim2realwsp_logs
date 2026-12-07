HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The load-balanced hold surrogate works on the training holds (44 starts). The original stays put (median -0.4 cm after 5 s, late slope about 0). E1 and WG4 settle about 1.7 cm higher (+1.72/+1.75 cm at 100 steps, late slope ~0), so the edit raises the hold by a bounded amount and does not drift. The target result is not usable: only 4 states met "both grasped and lifted at step 200", and even the original drifts there by -12 cm, so the starting states are not in equilibrium. Target holds often show grasp-contact flicker, so I'll instead use every target state in steps 150-450 (every 50 steps) that is in the success condition and in which the pot is nearly still. That gives more, and steadier, starting states. If the original stays near zero there too and WG4 settles 1-2 cm higher, that confirms the hold benefit in the target.

```python
def hold_starts2(Oarr, D, ts=range(150, 451, 50), vmax=0.002):
    sel_ = []
    for e in range(len(Oarr)):
        for t0 in ts:
            if D['phases'][e, t0, 5] and np.linalg.norm(Oarr[e, t0+1, :3] - Oarr[e, t0, :3]) < vmax:
                sel_.append(Oarr[e, t0])
    return np.stack(sel_)
for nm_, Oarr, D in [('TARGET', Otg, tg), ('TRAIN', Otr, tr)]:
    O0h = hold_starts2(Oarr, D); print(f"{nm_}: {len(O0h)} hold starts (success & still)")
    for wn_, W_ in [('orig', Wo), ('E1', WV), ('WG4', WG4)]:
        Z = surrogate_hold(W_, O0h, T=100); zm = Z.mean(2)
        print(f"   {wn_:5s} mean-arm rise cm t10 {np.median(zm[:,9]):5.2f} t30 {np.median(zm[:,29]):5.2f} t60 {np.median(zm[:,59]):5.2f} t100 {np.median(zm[:,99]):5.2f} (p10 {np.percentile(zm[:,99],10):5.2f}, p90 {np.percentile(zm[:,99],90):5.2f}) | r0-r1 diff t100 {np.median(Z[:,99,0]-Z[:,99,1]):5.2f} | late slope {np.median(zm[:,99]-zm[:,89])/10:.4f}")
```