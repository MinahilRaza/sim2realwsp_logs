HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, while the policy's arm actions are saturated. Everything the policy times against its own motion therefore lags. Its closing pulses, fired at train heights during a ~3× slower descent and reversed only after delayed finger feedback, push the fingers below the carton width above the carton (most target failures). Its in-motion release is also triggered before the slower carry has corrected x (ep 13 released at x = 0.158 vs 0.108 in train).

The carry traces show the policy deliberately "throws" the carton. In train ep 13, a7 goes negative at y ≈ 0.12, x ≈ 0.11 while moving toward the compartment, and the carton lands inside. In target ep 13 the same release happens at y ≈ 0.15 but x ≈ 0.16, because the hand's x path is ~5 cm off and corrects more slowly, so the carton lands outside and topples. That failure is secondary (1 target-specific episode); the grasp stage accounts for 6. Next I will compare, in the closed-loop arrival probe, mechanistically different gripper-side levers. Physically-scaled joint_vel/joint_acc readings (×1.9/×1.7 from the measured response ratios) restore the "still travelling" cue. A stronger gripper_qvel reading (×2, ×3) tests whether faster reaction to finger motion shortens the delayed pulses. A negative shift in the a7 bias raises the closing threshold. If one family clearly raises opening at arrival on the target plant without narrowing train-plant arrivals, that is the lever to pursue mechanistically. If none helps, the gripper fix needs a different pathway.

```python
def arr_metrics(Wd):
    out = {}
    for env in ['tg', 'tr']:
        r_, s_ = arrival_summary(Wd, env)
        ok = r_[:, 0] >= 0
        out[env] = dict(arr=int(ok.sum()), med_step=s_['med_step'], open_med=round(s_['open_med'], 1),
                        lt55=int((r_[ok, 1] < 55).sum()), lt60=s_['open_lt60'], min10_lt50=int((r_[ok, 3] < 50).sum()), lat=round(s_['lat_med'], 2))
    return out
def with_b7(Wd, db):
    W_ = {k: v.copy() for k, v in Wd.items()}; W_['b2'][7] += db; return W_
C = OrderedDict()
C['orig'] = {k: v.copy() for k, v in W.items()}
C['A vel1.4'] = make_edit({'joint_vel': 1.4})
C['V vel1.9 acc1.7'] = make_edit({'joint_vel': 1.9, 'joint_acc': 1.7})
C['Q gqvel x2'] = make_edit({'gripper_qvel': 2.0})
C['Q gqvel x3'] = make_edit({'gripper_qvel': 3.0})
C['b7 -0.2'] = with_b7(W, -0.2)
C['b7 -0.4'] = with_b7(W, -0.4)
for k, Wd_ in C.items():
    m = arr_metrics(Wd_)
    print('%-16s TG %s\n%-16s TR %s' % (k, m['tg'], '', m['tr']))
```