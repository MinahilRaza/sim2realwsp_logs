HYPOTHESIS: The target gripper's ramp is about 3x slower. The lift latch (h1 units 58, 19, 130, 3) fires when the arm stops descending, which in training coincides with finger contact. Fix A should keep the arm descending while the fingers are still closing, but over the 3x longer closure that produces deep grips. Deep grips then make the arm keep rising during carry and release late, and the 20-step opening delay turns that into drops outside the compartment.

Run 59 shows the finger-velocity information reaches the latch through many h0 units with mixed signs. Closing inhibits units 58 and 19 but pushes 130 and 3 toward the lift state. So a clean single-pathway latch edit is not available. The latch most likely reads finger velocity indirectly, in closed loop: finger velocity sets the descent drive, and the arm's own deceleration flips the latch. That explains why Fix A restores training-like per-step descent (-22 mm/step), and also why seed 4, which kept descending until contact, ended up with a low grip and a late release.

So I need to know what keeps a low-grip carry rising. I will test seed 4's target carry states (low grip) by swapping the carton-relative inputs (milk_to_eef position, milk position) to the values a normal grip (6.4 cm offset) would produce. If dz turns negative and a7 drops earlier, the late release is the policy reacting to how the carton sits in the hand. Then a deep-grip side effect of Fix A is a real risk, and a release-side anticipation or grip-height compensation would be worth considering. If the swap changes nothing, the continued rise comes from arm state alone.

```python
def carry_cf(s, ts, d=tg, W=Wc, off_new=0.064):
    e=int(np.where(seeds_tg==s)[0][0]) if d is tg else s
    o=d['obs'][e]
    rows=[]
    for t in ts:
        ob=o[t].copy()
        base=dz_of(W,ob[None])[0]; a7b=acts(W,ob[None])[0,7]
        off_cur = ob[51]-ob[9]
        shift = off_new-off_cur      # move carton down by shift (world z)
        o2=ob.copy(); o2[9]-=shift
        # m2e is in gripper frame; gripper z axis ~ pointing down -> recompute with R from eef_quat
        q=ob[52:56]; x_,y_,z_,w_=q
        R=np.array([[1-2*(y_*y_+z_*z_),2*(x_*y_-z_*w_),2*(x_*z_+y_*w_)],[2*(x_*y_+z_*w_),1-2*(x_*x_+z_*z_),2*(y_*z_-x_*w_)],[2*(x_*z_-y_*w_),2*(y_*z_+x_*w_),1-2*(x_*x_+y_*y_)]])
        o2[0:3]=ob[0:3]+R.T@np.array([0,0,-shift])
        o3=ob.copy(); o3[0:3]=o2[0:3]   # only m2e
        o4=ob.copy(); o4[9]=o2[9]       # only milk z
        rows.append((t, round(float(off_cur),3), round(float(base),1), round(float(dz_of(W,o2[None])[0]),1), round(float(dz_of(W,o3[None])[0]),1), round(float(dz_of(W,o4[None])[0]),1),
                     round(float(a7b),2), round(float(acts(W,o2[None])[0,7]),2)))
    return rows
print('(t, offset, dz base, dz both swapped, dz m2e only, dz milkz only, a7 base, a7 swapped)')
print('seed4 TG'); [print('  ',r) for r in carry_cf(4, range(176,226,6))]
print('seed17 TG'); [print('  ',r) for r in carry_cf(17, range(160,205,6))]
# check m2e consistency on real data: compare recorded m2e (lagged) with R^T(milk-eef) at previous step
e=int(np.where(seeds_tg==4)[0][0]); o=tg['obs'][e]; t=200
q=o[t-1,52:56]; x_,y_,z_,w_=q
R=np.array([[1-2*(y_*y_+z_*z_),2*(x_*y_-z_*w_),2*(x_*z_+y_*w_)],[2*(x_*y_+z_*w_),1-2*(x_*x_+z_*z_),2*(y_*z_-x_*w_)],[2*(x_*z_-y_*w_),2*(y_*z_+x_*w_),1-2*(x_*x_+y_*y_)]])
print('m2e recorded',np.round(o[t,0:3],4),' recomputed from t-1',np.round(R.T@(o[t-1,7:10]-o[t-1,49:52]),4))
```