HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. The policy reads its own motion from joint_vel and joint_acc as if the servo were stiff and immediate, so it misjudges "arrived" and its fast feedback lags. The velocity recalibration fixes part of this; the rest needs the readings to anticipate the 2 pending commands.

In the arrival probe, A (vel ×1.4) improves the target plant clearly but only partly: median arrival opening 66 → 77 mm, lateral offset 3.1 → 2.0 cm, but still 7/20 narrow arrivals (training 3/20). A2 is similar, and adding output gain (B) makes things worse (12/20 narrow), so "act more strongly" is not the answer. The principled complete version of the reading calibration is this: when deciding a[t], the policy should read the joint velocity and acceleration that its own command history a[..t-1] would have produced in the training servo. That is what it saw in training at the moment its action took effect. The target only shows the response to a[..t-3] through a softer servo. I'll estimate this "training-equivalent reading" as a data model. First I generate it by running the fitted training step map on the recorded target commands, undelayed. Then, per joint, I regress it on the target's observed (vel, acc). As a consistency check, the same construction on training data should reproduce the observed readings almost exactly. If the per-joint regression explains the equivalent readings well (R² ≳ 0.8) with coefficients well beyond simple scaling, it gives a calibrated predictor to build into the first layer, combining the stiffness ratio and the delay.

```python
def equiv_readings(act, JMsrc):
    E, T, _ = act.shape; v = np.zeros((E, T, 7)); ac = np.zeros((E, T, 7))
    for t in range(T-1):
        a = np.clip(act[:, t, :7], -1, 1)
        v[:, t+1] = JMsrc[:,0,0]*v[:, t] + JMsrc[:,0,1]*a
        ac[:, t+1] = JMsrc[:,1,0]*v[:, t] + JMsrc[:,1,1]*a
    return v, ac
# consistency check on training data: training-servo response to training actions vs observed
v_chk, a_chk = equiv_readings(act_tr[:20], JM_tr)
ov = obs_tr[:20,:,OBS_FIELDS['joint_vel']]; oa = obs_tr[:20,:,OBS_FIELDS['joint_acc']]
r2 = lambda y, yh: 1 - ((y-yh)**2).mean()/y.var()
print('train consistency R2 vel', [round(r2(ov[:,20:,j], v_chk[:,20:,j]),3) for j in range(7)])
print('train consistency R2 acc', [round(r2(oa[:,20:,j], a_chk[:,20:,j]),3) for j in range(7)])
# target: equivalent readings from target policy outputs (undelayed) through the TRAIN servo
v_eq, a_eq = equiv_readings(act_tg, JM_tr)
tv = obs_tg[:,:,OBS_FIELDS['joint_vel']]; ta = obs_tg[:,:,OBS_FIELDS['joint_acc']]
print('target: R2 of identity (obs as is) for v_eq:', [round(r2(v_eq[:,20:,j], tv[:,20:,j]),2) for j in range(7)])
print('target: R2 of 1.4*vel for v_eq:', [round(r2(v_eq[:,20:,j], 1.4*tv[:,20:,j]),2) for j in range(7)])
MAPS = np.zeros((7,2,2))
for j in range(7):
    X = np.stack([tv[:,20:,j].ravel(), ta[:,20:,j].ravel()],1)
    for k, y in enumerate([v_eq[:,20:,j].ravel(), a_eq[:,20:,j].ravel()]):
        c,*_ = np.linalg.lstsq(X, y, rcond=None); MAPS[j,k] = c
        print(f'joint {j} {"v_eq" if k==0 else "a_eq"} = {c[0]:+.3f}*vel {c[1]:+.4f}*acc   R2 {1-((y-X@c)**2).mean()/y.var():.3f}')
```