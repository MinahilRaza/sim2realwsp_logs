HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel cues and delays its finger-feedback brake. The final descent onto the carton is also ~3× slower (−0.082 vs −0.245 cm/step), much more than the 0.72× servo speed ratio, so the gripper closes before the fingertips reach the carton.

The descent measurement rules out a simple speed limit. The main descent joint (joint 1, dz/dq ≈ −0.59 m/rad) is saturated 90–94% of the time in both environments. Joint 3 (+0.35) and joint 5 (+0.18), which raise the hand, are also largely saturated, so the net descent is a difference of opposing joint motions. A uniform 0.72× slow-down would give about −0.18 cm/step; the observed −0.082 means the balance between descending and lifting joints has shifted. I will decompose the descent into per-joint contributions (dz/dq_j × mean dq_j) and compare action signs and joint displacements between train and target in the rel z 10 → 7.5 cm window. If one joint's lifting contribution has grown relative to joint 1's descent, for example because the policy commands joint 3/5 differently in target or because joint 1 responds more slowly, that names the arm pathway to examine next. If the contributions all shrink proportionally, the slow descent is just geometry plus saturation and only the gripper side can compensate.

```python
def descent_decomp(obs, act, ph, n):
    D, A_, S_ = [], [], []
    for e in range(n):
        relz = (obs[e, :, 51] - obs[e, :, 9]) * 100; lat = np.linalg.norm(obs[e, :, 49:51] - obs[e, :, 7:9], axis=1) * 100
        g0 = np.argmax(ph[e, :, 1]) if ph[e, :, 1].any() else 300
        m = np.where((relz[:g0] < 10) & (relz[:g0] > 7.5) & (lat[:g0] < 4))[0]
        m = m[m < 499]
        if len(m) < 2: continue
        dq = obs[e, m + 1, 14:21] - obs[e, m, 14:21]
        D.append(dq.mean(0)); A_.append(act[e, m, :7].mean(0)); S_.append(np.diff(obs[e, :, 51])[m].mean())
    return np.array(D), np.array(A_), np.array(S_)
Dr, Ar, Sr_ = descent_decomp(obs_tr, act_tr, ph_tr, 100); Dg, Ag, Sg_ = descent_decomp(obs_tg, act_tg, ph_tg, 20)
print('mean dq per step (rad) train :', np.round(Dr.mean(0), 4)); print('mean dq per step (rad) target:', np.round(Dg.mean(0), 4))
print('ratio tg/tr:', np.round(Dg.mean(0) / Dr.mean(0), 2))
print('mean action train :', np.round(Ar.mean(0), 2)); print('mean action target:', np.round(Ag.mean(0), 2))
print('dz contribution cz*dq (cm/step) train :', np.round(cz * Dr.mean(0) * 100, 3), ' sum %.3f (measured %.3f)' % ((cz * Dr.mean(0)).sum() * 100, Sr_.mean() * 100))
print('dz contribution cz*dq (cm/step) target:', np.round(cz * Dg.mean(0) * 100, 3), ' sum %.3f (measured %.3f)' % ((cz * Dg.mean(0)).sum() * 100, Sg_.mean() * 100))
# matched episodes only (eps present in both)
```