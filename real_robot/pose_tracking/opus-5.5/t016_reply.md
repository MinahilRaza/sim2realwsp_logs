HYPOTHESIS: In the target environment the measured arm does not follow the reference generator the way it does in training, so the policy's near-goal feedback produces oscillation. The best-fit lag is only 1–2 steps in both environments, but the residual is 3–8× larger on the robot, which suggests a systematic tracking offset or response difference rather than (or in addition to) pure delay.

The lag test was informative. In training the arm lags the reference by 1 step with RMS 0.003–0.013 rad. On the robot the best lag is also 1–2 steps, but the RMS tracking error is 0.025–0.031 rad, and it barely improves with shifting. So the dominant mismatch is not a plain time delay. Next I will split the tracking error (arm_q − ref) per joint into a mean offset and a fluctuating part, and look at it separately during fast motion and near the goal. A consistent per-joint offset (e.g. sag on the shoulder/elbow under gravity, or an offset in the reported joint angle) would point to a static bias. A fluctuating error would point to dynamics: overshoot, a different response or a stale command.

```python
def track_stats(ref, q, refv):
    e = q - ref
    mov = np.abs(refv).max(1) > 0.2
    return e, mov
names6=['sh0','sh1','el0','el1','wr0','wr1']
print('TRAIN')
for e in [1,2,3,4,5]:
    L=int(tr['length'][e]); ref=tr['reference_q'][e,:L-1]; q=tr['arm_q'][e,1:L]; rv=tr['reference_qd'][e,:L-1]
    er,mov=track_stats(ref,q,rv)
    print(e,'still mean',np.round(er[~mov].mean(0),4),'std',np.round(er[~mov].std(0),4),'| mov mean',np.round(er[mov].mean(0),3))
print('TARGET')
for k in [1,2,3,5,6,9,10]:
    dfk=logs[k]; ref=dfk[[f'arm_ref_q[{i}]' for i in range(6)]].values[:-1]; q=dfk[[f'arm_q[{i}]' for i in range(6)]].values[1:]
    rv=dfk[[f'arm_ref_v[{i}]' for i in range(6)]].values[:-1]
    ok=np.isfinite(ref).all(1)&np.isfinite(q).all(1)
    er,mov=track_stats(ref[ok],q[ok],rv[ok])
    print(k,'still mean',np.round(er[~mov].mean(0),4),'std',np.round(er[~mov].std(0),4),'| mov mean',np.round(er[mov].mean(0),3), 'nstill',(~mov).sum())
```