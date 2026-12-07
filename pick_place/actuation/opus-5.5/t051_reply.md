HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff, so joint_vel readings are about half of what the policy's training plant gives for the same commands. The policy uses those readings both as arm feedback and as a "still travelling → keep open" gripper cue, so it closes early and misjudges its approach. Recalibrating the velocity reading by the plant-gain ratio restores much of the intended approach.

The dose-response shows the benefit is carried by joint_vel, not joint_acc. Acc ×1.7 alone makes things worse (11 narrow arrivals), and adding acc to vel changes little. Narrow (<55 mm) target arrivals fall 9 → 7 → 3–4 → 6 as vel scales 1 → 1.4 → 1.7–1.9 → 2.2, so the best region sits at the measured velocity response ratio (1/0.52 ≈ 1.9) and degrades beyond it. Arrival on the train plant breaks from ×1.7 upward, consistent with a recalibration that is right only for the softer plant. Next I will check whether the stiffness change, and so the right velocity scale, is uniform across joints or joint-specific. I will print the fitted per-joint step maps (vel persistence and action gain) for both plants and their ratios. A per-joint scale from the fitted ratios would be more justified than one global factor. If the ratios are uniform (~0.5), the global ×1.9 is the physical value. If they vary, I will build a per-joint candidate.

```python
np.set_printoptions(suppress=True, precision=3, linewidth=160)
print('rows: joint; maps [vel_n = a*vel + b*act], [acc_n = c*vel + d*act], [dq = e*vel + f*act]')
print('JM_tr:\n', JM_tr.reshape(7, 6))
print('JM_tg:\n', JM_tg.reshape(7, 6))
print('R2 tr:\n', R2_tr.T, '\nR2 tg:\n', R2_tg.T)
print('action-gain ratio tg/tr  vel: ', np.round(JM_tg[:, 0, 1] / JM_tr[:, 0, 1], 2))
print('action-gain ratio tg/tr  acc: ', np.round(JM_tg[:, 1, 1] / JM_tr[:, 1, 1], 2))
print('action-gain ratio tg/tr  dq : ', np.round(JM_tg[:, 2, 1] / JM_tr[:, 2, 1], 2))
# steady-state velocity per unit sustained action: b/(1-a)
ss_tr = JM_tr[:, 0, 1] / (1 - JM_tr[:, 0, 0]); ss_tg = JM_tg[:, 0, 1] / (1 - JM_tg[:, 0, 0])
print('steady-state vel per action tr:', np.round(ss_tr, 3), '\n                           tg:', np.round(ss_tg, 3), '\n ratio:', np.round(ss_tg / ss_tr, 2))
# empirical |vel| ratio during saturated approach, per joint
def sat_vel(obs, act, n):
    v = []
    for e in range(n):
        for j in range(7):
            pass
    m = np.abs(act[:n, 20:100, :7]) > 0.98
    V_ = np.abs(obs[:n, 20:100, 35:42])
    return np.array([V_[..., j][m[..., j]].mean() for j in range(7)])
print('mean |vel| while that joint saturated (steps 20-100): tr', np.round(sat_vel(obs_tr, act_tr, 100), 3), ' tg', np.round(sat_vel(obs_tg, act_tg, 20), 3))
print('ratio', np.round(sat_vel(obs_tg, act_tg, 20) / sat_vel(obs_tr, act_tr, 100), 2))
```