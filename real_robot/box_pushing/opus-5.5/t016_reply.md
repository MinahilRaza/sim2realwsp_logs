HYPOTHESIS: The ±0.15 velocity cap and the extra delay in the target's base velocity path (0.45 s lateral) make the robot overshoot when it pushes and turns the box. The box gets over-rotated or over-pushed past the goal, and the policy, trained mostly on counter-clockwise corrections, spends long periods walking around to correct in the reverse direction.

The projected-gravity counterfactual rules out the body-pitch offset as a network-level cause. Setting gravity x to the training value changes clipped actions by only about 0.01, so the level body in the target matters at most physically, not through the network. A clue from the earlier statistics is that the target yaw error e is often negative (mean sin e ≈ -0.01 vs +0.52 in training). The robot also orbits in both directions in the target (mean vy, wz ≈ 0), whereas in training it orbits mostly counter-clockwise (vy ≈ -0.2, wz ≈ +0.21). I will now quantify overshoot: the fraction of time the box is over-rotated (e < -5°) and how often the yaw error changes sign, in both environments. I will also measure position overshoot, as the number of reversals of the goal direction in the box's motion. If target rollouts spend much more time over-rotated, with many sign changes, while training rarely overshoots, overshoot is the mechanism. If not, the slowness is uniform and the cap alone explains it.

```python
def yaw_stats(D,E):
    rows=[]
    for k in range(E):
        n=int(D['length'][k]); o=D['obs'][k,:n]; e=np.arctan2(o[:,44],o[:,45])
        # sign changes with hysteresis 5 deg
        s=0; ch=0
        for v in e:
            if v>np.deg2rad(5) and s<=0: ch += (s<0); s=1
            elif v<-np.deg2rad(5) and s>=0: ch += (s>0); s=-1
        gr = o[:,31:33]
        rows.append(dict(k=k, frac_e_neg5=(e<np.deg2rad(-5)).mean().round(3), frac_e_pos5=(e>np.deg2rad(5)).mean().round(3), sign_changes=ch,
                         min_e_deg=np.rad2deg(e.min()).round(0), e0=np.rad2deg(e[0]).round(0)))
    return pd.DataFrame(rows)
a=yaw_stats(tg,16); b=yaw_stats(tr,16)
print(pd.concat([a.add_prefix('tg_'), b.add_prefix('tr_')],axis=1).to_string())
b100 = yaw_stats(tr,100); print('train all 100: mean frac_e_neg5', b100.frac_e_neg5.mean().round(3), 'mean sign changes', b100.sign_changes.mean().round(2))
print('target: mean frac_e_neg5', a.frac_e_neg5.mean().round(3), 'mean sign changes', a.sign_changes.mean().round(2))
```