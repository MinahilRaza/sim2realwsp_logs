HYPOTHESIS: The ±0.15 base velocity cap (fixed by Fix A) and the extra lag remain the main differences. In addition, the target's arm-control stage puts shoulder pitch sh1 at about 0.28 rad abs (rel +0.42) instead of about 0.40 (rel +0.54) for the same saturated command. The cause appears to be the dropped body-pitch command: in training the robot was pitched nose-up about 0.09 rad, so the world-frame arm angle is similar (≈0.31 vs 0.28 rad below horizontal), but the policy reads a different sh1 joint value.

The trace shows where the shortfall arises. The policy commands sh1 = 0.46 abs; the target controller clamps it to 0.45 (joint range); the arm-control network then outputs a reference of only 0.28, which the arm tracks. In training the same network brings the joint to about 0.40. el0 is clamped at about 1.15 abs in both environments, and the target's pose_target is identically zero. So the body-pitch output that tilted the training robot nose-up 5° is not applied on the robot. A body-pitch difference of 0.09 rad almost exactly matches the 0.12 rad sh1 difference in joint space. Next I will measure how strongly the policy's actions depend on the sh1 reading. On target observations I will set sh1_rel from its recorded value to +0.12 higher (training-like) and look at each action, overall and in the near_box phase. If actions change substantially (e.g. > 0.1), the policy misreads its arm configuration in the target, and an input-offset correction (shifting b0 by W0[:, sh1]·0.12) would be a justified, physically-motivated edit. If the change is small, the arm difference is irrelevant to the network.

```python
X=Otg[::4].copy(); Nn=Ntg[::4]
XA=X.copy(); XA[:,34:37]*=0.5
b=np.clip(fwd(WA,XA),-1,1)
for dq in [0.06,0.12]:
    Xm=XA.copy(); Xm[:,10]+=dq; d=np.clip(fwd(WA,Xm),-1,1)-b
    print('sh1_rel +%.2f: all mean|d|'%dq, np.abs(d).mean(0).round(3), ' near mean|d|', np.abs(d[Nn]).mean(0).round(3), ' mean d (all)', d.mean(0).round(3))
# same on training obs (reverse): sh1 -0.12
Xt=Otr[::4].copy(); Xt[:,34:37]*=0.5; bt=np.clip(fwd(WA,Xt),-1,1)
Xm=Xt.copy(); Xm[:,10]-=0.12; d=np.clip(fwd(WA,Xm),-1,1)-bt
print('train obs sh1_rel -0.12: mean|d|', np.abs(d).mean(0).round(3), ' mean d', d.mean(0).round(3))
```