HYPOTHESIS: in marginal contacts the policy keeps running its approach routine (open fingers) rather than clamping the engaged lever; the target's lower friction makes such marginal contacts and in-grasp lever slides more frequent; hidden unit 148, which switches on when the hand engages the handle, can carry an added clamping signal to the gripper output.

Unit 148 happens to be active at t=0 (home pose), so my switch-on time was wrong; I'll recompute it as the first activation after step 20 and print its time course in a typical episode alongside distance and finger openings, so I know whether it fires before or after the fingers have opened enough (~0.03). The sign-flip counts in the opening window (10–20% of steps for α=0.3–1.0) are already a warning that the unit is partly on while the fingers are opening; the time-course will tell whether those flips occur early (dangerous) or at the very end of the opening (harmless).

```python
rows=[]
for e in range(100):
    h=H1[e,:,148]; g2=-Otr[e,:,61]; g1=Otr[e,:,60]; dd=d[e]
    on=np.where((h>0.5)&(np.arange(500)>20))[0]; t_on=int(on[0]) if len(on) else -1
    t_g=int(np.argmax((g1>0.03)&(g2>0.03))) if ((g1>0.03)&(g2>0.03)).any() else -1
    rows.append((e,t_on,t_g,dd[t_on] if t_on>=0 else np.nan,g2[t_on] if t_on>=0 else np.nan))
U=pd.DataFrame(rows,columns=['ep','t_on148','t_fingers_open','d_at_on','f2_at_on'])
print(U.describe().loc[['mean','std','min','max']].round(3))
e=3
print(" t | h148  d  f1 f2 a7 hq")
for t in range(0,70,3):
    print(f"{t:3d} | {H1[e,t,148]:+.2f} {d[e,t]:.3f} {Otr[e,t,60]:.3f} {-Otr[e,t,61]:.3f} {Atr[e,t,7]:+.2f} {hq[e,t]:.2f}")
```