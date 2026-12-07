HYPOTHESIS: The target cube is about 3x heavier, so the policy's learned payload support (0.91 mm/step-equivalent in training holds) falls short of the 2.52 now needed. Held cubes sag, and marginal grasps press the cube into the table instead of lifting it. A feed-forward equal to the measured extra weight, gated on the closed gripper, makes the static force balance on the cube identical to training.

The size and direction of the feed-forward are robust. The per-pair matched hold difference is 1.3-2.05 mm/step in 13 of 14 pairs, with tight bootstrap ranges on the pitch joints (j1 -0.052 to -0.041, j3 +0.024 to +0.031, j5 +0.014 to +0.030). An independent unmatched comparison of all held episodes (95 train, 16 target) gives the same direction and 1.61 mm/step against Fix A's 1.70. The held support ratio, 2.52 / 0.91 = 2.8, matches the mass-ratio estimate. In a stall like ep16 the net table force with Fix A equals what the light cube would see, which is why I keep the physically estimated size rather than enlarging it to fit stalls. One open risk is the closed-empty false positive of the h191 gate. I will sweep the arm height in closed-empty states (whole-arm raise or lower of -6 to +12 mm, via the fitted Jacobian) and record a7 and the vertical command under the original and Fix A policies. This shows whether the roughly 3 mm higher hover that Fix A causes moves the policy toward re-opening (good), toward staying shut (bad), or neither.

```python
def raise_arm(S,dlt):  # whole arm up by dlt (m): joints via pinv J, eef z up, g2c_z down; cube stays
    Sc=S.copy(); dq=Jp@np.array([0,0,dlt]); Sc[:,10:17]+=dq; Sc[:,17:24]=np.cos(Sc[:,10:17]); Sc[:,24:31]=np.sin(Sc[:,10:17])
    Sc[:,47]+=dlt; Sc[:,9]-=dlt; return Sc
CE={'tg15 deadlock':Otg[15,200:480:5],'train deadlocks':sets['train closed-empty deadlocks (last100)'],
    'tg0 pre-reopen':Otg[0,155:172],'tg8 pre-reopen':Otg[8,126:141]}
for nm,S in CE.items():
    s=f"{nm:16s} a7(or/fixA) by raise mm:"
    for dmm in [-6,-3,0,3,6,12]:
        Sc=raise_arm(S,dmm/1000)
        s+=f" {dmm:+d}:{policy_act(Wor,Sc)[:,7].mean():+.2f}/{policy_act(WA,Sc)[:,7].mean():+.2f}"
    u0=uz(policy_act(Wor,S)).mean()*1e3; u1=uz(policy_act(WA,S)).mean()*1e3
    print(s, f"| uz or {u0:+.1f} fixA {u1:+.1f}")
```