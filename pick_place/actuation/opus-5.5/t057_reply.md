HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel readings (arm feedback and the "still travelling → keep the gripper open" cue). It also defeats the policy's finger-feedback brake: in train, a tentative closing pulse is reversed after the fingers visibly move, but in target the reversal reaches the fingers 2 steps late and the gripper closes to ~45 mm above the carton.

The traces of the remaining narrow cases under vel ×1.4/×1.7 all show the same pattern. a7 rises smoothly through zero at rel z ≈ 10–10.5 cm and stays positive for 4–6 steps while the fingers move 80 → 53 mm, and the reversal (when it comes) is too late. In recorded train ep 9 the policy reversed once the opening reached ~60–66 mm, and that reversal took effect immediately. So the remaining failure is the delayed gripper loop, not the arm. The candidate fix is delay compensation of the finger reading: let the policy read the opening it will have about 2 steps later (qpos + τ·qvel). That only works if the brake actually reads finger position (gripper_qpos) rather than finger velocity. I will measure the a7 sensitivity at recorded pre-grasp closing states (opening 55–78 mm, rel z > 7 cm) to a 10 mm smaller opening and to a typical closing finger velocity. A clearly negative a7 response to a smaller opening means a position-based brake, and the qpos predictor is the right edit. If only the velocity term matters, the predictor would add nothing beyond the failed gqvel-gain test.

```python
def close_window_states(obs, ph, n):
    S = []
    for e in range(n):
        op = opening(obs[e]); relz = (obs[e, :, 51] - obs[e, :, 9]) * 100
        g0 = np.argmax(ph[e, :, 1]) if ph[e, :, 1].any() else 500
        for t in range(1, g0):
            if 55 < op[t] < 78 and relz[t] > 7 and tiltdeg(obs[e, t]) < 10:
                S.append(obs[e, t])
    return np.array(S)
Sg = close_window_states(obs_tg, ph_tg, 20); Sr = close_window_states(obs_tr, ph_tr, 100)
print('states: target %d train %d' % (len(Sg), len(Sr)))
qv_close = np.median(np.r_[obs_tg[..., 62][obs_tg[..., 62] < -0.02], obs_tr[..., 62][obs_tr[..., 62] < -0.02]])
print('typical closing finger vel (finger0) %.3f m/s' % qv_close)
for nm_, S_ in [('target', Sg), ('train', Sr)]:
    a0 = policy_act(W, S_)[:, 7]
    Sp = S_.copy(); Sp[:, 60] -= 0.005; Sp[:, 61] += 0.005    # 10 mm less open
    Sv = S_.copy(); Sv[:, 62] = qv_close; Sv[:, 63] = -qv_close  # fingers closing
    Sv0 = S_.copy(); Sv0[:, 62] = 0; Sv0[:, 63] = 0               # fingers still
    Sjv = S_.copy(); Sjv[:, 35:42] *= 1.4
    print('%s: a7 mean %.2f | -10mm open: d=%.2f | closing vel: d=%.2f | still fingers: d=%.2f | joint_vel x1.4: d=%.2f' % (
        nm_, a0.mean(), (policy_act(W, Sp)[:, 7] - a0).mean(), (policy_act(W, Sv)[:, 7] - a0).mean(),
        (policy_act(W, Sv0)[:, 7] - a0).mean(), (policy_act(W, Sjv)[:, 7] - a0).mean()))
    print('    frac a7>0: orig %.2f  -10mm %.2f  closingvel %.2f  still %.2f' % (
        (a0 > 0).mean(), (policy_act(W, Sp)[:, 7] > 0).mean(), (policy_act(W, Sv)[:, 7] > 0).mean(), (policy_act(W, Sv0)[:, 7] > 0).mean()))
```