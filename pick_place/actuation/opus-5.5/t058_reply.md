HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel readings (arm feedback and the "still travelling → keep the gripper open" cue). Because of the delay, any tentative closing pulse, which the policy reverses only after it sees finger motion (its brake reads both finger position, −0.35 in a7 per 10 mm, and finger velocity, −0.39), now runs about 4–5 steps before the reversal lands and closes the gripper above the carton.

The sensitivity test confirms the brake has both a position and a velocity component, and they react about equally in target and train. This means a stronger brake can at best shave a step off each pulse. With a sign-integrating gripper (~10 mm of target change per step), the 2-step command pipeline plus 1-step observation plus 2-step reversal makes any pulse cost ~40–50 mm in target. Prevention, not braking, is what matters, and that is what the joint_vel recalibration does: it keeps a7 negative while the arm is still moving (−0.48 on target closing-window states at ×1.4). Next, in the 100-state target-plant probe (20 recorded states with their own maps, 80 new ones), I will compare vel ×1.4 alone against three additions: a delay-compensating finger-position predictor (gripper_qpos + 0.1 s·gripper_qvel), a stronger finger-velocity reading, and acc ×1.4. vel ×1.6 is included for dose reference. If the predictor adds little on top of ×1.4, that confirms prevention dominates and the gripper brake is not worth editing.

```python
def add_qpos_predictor(Wd, tau):
    W_ = {k: v.copy() for k, v in Wd.items()}
    for pj, vj in [(60, 62), (61, 63)]:
        col = W_['W0'][:, pj].copy()
        W_['W0'][:, vj] += col * tau * sdv[vj] / sdv[pj]
        W_['b0'] += col * tau * mu[vj] / sdv[pj]
    return W_
def probe100(Wd, env='tg'):
    r20 = np.array([arrival_probe2(Wd, e, env, obs_tr, act_tr, KM[e][:2]) for e in range(20)])
    r80 = np.array([arrival_probe2(Wd, e, env, obs_tr, act_tr, KMT[e]) for e in range(20, 100)])
    r_ = np.r_[r20, r80]; ok = r_[:, 0] >= 0
    return r_, dict(arr=int(ok.sum()), med=float(np.median(r_[ok, 0])), open_med=round(float(np.nanmedian(r_[:, 1])), 1),
                    lt55=int((r_[ok, 1] < 55).sum()), min10_lt50=int((r_[ok, 3] < 50).sum()), lat=round(float(np.nanmedian(r_[:, 2])), 2),
                    lat_gt3=int((r_[ok, 2] > 3).sum()))
V14 = make_edit({'joint_vel': 1.4})
C3 = OrderedDict([('orig', W), ('vel1.4', V14), ('vel1.6', make_edit({'joint_vel': 1.6})),
                  ('vel1.4+qpospred0.1', add_qpos_predictor(V14, 0.1)), ('vel1.4+gqvel2', make_edit({'joint_vel': 1.4, 'gripper_qvel': 2.0})),
                  ('vel1.4+acc1.4', make_edit({'joint_vel': 1.4, 'joint_acc': 1.4})), ('vel1.9', make_edit({'joint_vel': 1.9}))])
P100 = {}
for k, Wd_ in C3.items():
    r_, s_ = probe100(Wd_); P100[k] = r_
    print('%-20s %s' % (k, s_))
```