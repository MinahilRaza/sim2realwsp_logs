HYPOTHESIS: The target cube is about 3x heavier. In marginal grasps (cube tilted 20-35° or gripped 1-2 cm above its centre) the policy's lift-off drive is weak and oscillates. In training, the light cube responds to this oscillation and creeps up until the grasp resolves; the heavy cube does not move, so the policy settles into a static pressing equilibrium (uz ≈ -4 to -8 mm/step) and stalls for hundreds of steps.

The onsets confirm a mechanism specific to the heavier cube. In the same marginal grasps, training ep16 and ep18 show a period-2 chatter (±10-17 mm/step) during which the light cube creeps up by 6-9 mm, and both later lift. Their target twins show no chatter: the heavy cube stays still, the inputs are constant, and the policy sits at a constant -4.5 (ep16) or -8 (ep18) mm/step. The target cube's weight needs about +2.5 mm/step of net lift. Fix A raises these fixed points by only 1.6 mm/step (to -2.9 and -6.5), so it is necessary but not sufficient for the tilted-grasp stalls. To see what holds the lift drive down, I will decompose the vertical command into per-unit h1 contributions. I will compare normal lift-off states (training, closed on cube near the table, uz > 10) with the target stall states, and list the units that contribute most to the difference along with their 'closed' and 'lifted' roles. If a few units carrying the lift drive are partly switched off in stall states by grasp-geometry inputs (g2c_z, cube tilt), the cause-level edit is to make the lift drive while gripping less dependent on grasp geometry, scaled by the payload.

```python
W2o=load_original('W2')
def uz_contrib(S, W=Wor):
    h1=policy_forward(W,S)[4]; return h1*vz_unit[None,:]*1e3, h1
stall_S=np.concatenate([Otg[6,127:466:3],Otg[16,94:463:3],Otg[18,88:350:3]])
cr,hr=uz_contrib(ref); cs,hs=uz_contrib(stall_S)
print("total linear uz: ref %.1f stall %.1f (b2 term %.1f)"%(cr.sum(1).mean(),cs.sum(1).mean(), 0.05*Jz@load_original('b2')[:7]*1e3))
diff=cr.mean(0)-cs.mean(0); o=np.argsort(-np.abs(diff))[:15]
print("unit vz_unit | h1 ref  h1 stall | contrib ref stall diff | h1 hold-mean  h1 reach-mean")
hh_=policy_forward(Wor,Str)[4].mean(0); hr_=h1r.mean(0)
for j in o:
    print(f"{j:4d} {vz_unit[j]*1e3:+6.2f} | {hr[:,j].mean():+.2f} {hs[:,j].mean():+.2f} | {cr[:,j].mean():+6.2f} {cs[:,j].mean():+6.2f} {diff[j]:+6.2f} | {hh_[j]:+.2f} {hr_[j]:+.2f}")
print("sum of top15 diff %.1f of total %.1f"%(diff[o].sum(), diff.sum()))
```