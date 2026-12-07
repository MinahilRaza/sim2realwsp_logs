HYPOTHESIS: The target cube is larger and much heavier. While carrying, the extra weight (load ≈0.069 lift units) plus the wider finger reading of the bigger cube (≈0.045) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The recorded carry heights fluctuate little (median sd 1.2 mm; 3-4 mm in eps 1 and 3). So a +0.44 cm rise (E1 as designed) would lift both carry failures (ep 10, 15) above 0.84: 19/20 by final z, 18/20 by mean − 1 sd. A ~0.9 cm rise gives 19/20 on both criteria; ep 2, an approach miss, stays a failure either way. To compare fundamentally different fixes, I will now test an input-side alternative (C). It recalibrates the network's reading of absolute height (cube_z and eef_z together, gripper_to_cube unchanged) through b0, so the policy perceives itself lower and lifts higher. This would be ungated, so it must not disturb the approach. Next I will measure, for perceived-height shifts of −0.5, −1.0 and −1.5 cm, the change in carry lift and in approach and table arm actions (mean |Δa|, lift change and gripper sign flips) in both environments. If approach actions change by ≳0.03 on average, (C) is unsafe and E1-style gated anticipation is the better mechanism.

```python
def shift_height(O,dz):
    X=O.copy(); X[:,2]+=dz; X[:,47]+=dz; return X
rows=[]
for lab,D,nE,P in [('train',tr,100,Pft),('target',tg,20,Pfg)]:
    O=D['obs'][:nE].reshape(-1,60); p=P.reshape(-1)
    for k,nm in names.items():
        mm=p==k; base=policy_act(W0o,O[mm])
        for dz in [-0.005,-0.01,-0.015]:
            a1=policy_act(W0o,shift_height(O[mm],dz)); da_=a1-base
            rows.append(dict(env=lab,phase=nm,dz=dz,mean_abs_arm=np.abs(da_[:,:7]).mean(),dlift=(da_[:,:7]@Jz).mean(),dgrip=da_[:,7].mean(),
                             grip_flip=(np.sign(a1[:,7])!=np.sign(base[:,7])).mean()))
print(pd.DataFrame(rows).round(4).to_string())
```