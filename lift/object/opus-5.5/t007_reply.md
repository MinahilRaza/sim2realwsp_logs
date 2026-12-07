HYPOTHESIS: The target cubes are larger (half 2.4-2.5 cm) and heavier. (1) During the approach the policy starts closing the gripper while it is still above the cube, possibly because it has stalled on the cube top. (2) During the hold the policy settles about 1 cm lower, with a weaker and more fluctuating gripper command, so the cube hovers at or below the 0.84 m threshold.

The steady-hold statistics show the target holds the cube lower (cube 0.851 vs 0.863, eef 0.854 vs 0.863) with a wider finger separation (0.056 vs 0.042). The policy also pushes the shoulder differently (a1 −0.11 vs +0.10) and its gripper command is weaker (0.60 vs 0.74). That fits both a heavier load and a changed reading of the inputs, so I need to separate the two. Next I will zoom in on the approach in the early-close episodes (ep 18, ep 2, and ep 6/16 with slow reach), stepping 66-90 one step at a time. I want to see whether the eef stalls (contact on the cube top) before the gripper command turns positive, or whether the command flips while the eef is still moving freely. If the command flips while the eef is still descending freely, the cause is an input-reading effect (shifted cube z / gripper_to_cube). If the eef stalls first, a physical collision with the larger cube triggers it.

```python
def fine(D,e,t0,t1):
    o=D['obs'][e]; a=D['actions'][e]; r=range(t0,t1)
    return pd.DataFrame({'t':list(r),'ga':a[r,7],'q0':o[r,56],'eefz':o[r,47],'vz':np.r_[np.nan,np.diff(o[t0-1:t1,47])][1:] if t0>0 else np.nan,
                         'dx':o[r,7],'dy':o[r,8],'dz':o[r,9],'cz':o[r,2],'cx':o[r,0],'cy':o[r,1]})
for e in [18,2]:
    print('EP',e)
    print(pd.concat([fine(tr,e,66,90).add_prefix('tr_'), fine(tg,e,66,90).drop(columns='t').add_prefix('tg_')],axis=1).round(4).to_string())
```