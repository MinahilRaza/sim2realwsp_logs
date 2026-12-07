HYPOTHESIS: The policy's phase/progress cue is a posture coordinate s (eef tilt + shoulder/elbow swivel) that tracks task progress in training; in the target, compliant/latent actuation drives s to ≈ +8 during the handle turn, so the policy behaves as if the door were open and stops pushing the handle before the latch releases.

The re-route edit is saved (W0, b0; 48% of W0 entries touched, max change 0.93) and reproduces the stall actions after reload. For the required comparison I will now evaluate two fundamentally different alternatives on the same offline checks: (A) output-gain compensation for the weaker controller (W2/b2 joint rows ×1.25 and ×1.5) and (B) velocity-lead compensation for the 2-step latency (joint_pos and gripper_qpos inputs anticipated by 0.1 s via their velocity columns in W0/b0); the prediction is that neither changes the stall actions (a[1] stays ≈ 0.1, velocities are ≈ 0 there), so they cannot fix the recorded failures, whereas their training-side action changes are not smaller. I will also check the sensitivity of my edit to the estimate of d̂ by recomputing it from two disjoint halves of the failing episodes.

```python
# (A) output gain
def gain_W(W, s):
    Wm = {k: v.copy() for k, v in W.items()}; Wm['W2'][:7] *= s; Wm['b2'][:7] *= s; return Wm
# (B) lead compensation tau seconds: joint_pos <- joint_pos + tau*joint_vel ; gripper_qpos <- + tau*gripper_qvel
def lead_W(W, tau):
    Wm = {k: v.copy() for k, v in W.items()}
    for j in range(7):
        cp, cv = 14 + j, 35 + j
        Wm['W0'][:, cv] += W['W0'][:, cp] * tau * sd_[cv] / sd_[cp]
        Wm['b0'] += W['W0'][:, cp] * tau * mean_[cv] / sd_[cp]
    for j in range(2):
        cp, cv = 60 + j, 62 + j
        Wm['W0'][:, cv] += W['W0'][:, cp] * tau * sd_[cv] / sd_[cp]
        Wm['b0'] += W['W0'][:, cp] * tau * mean_[cv] / sd_[cp]
    return Wm
print('train turn ref                        ', ref_turn.round(2))
full_report(W, 'original')
full_report(current_weights(), 'SAVED re-route')
full_report(gain_W(W, 1.25), 'alt A: gain x1.25')
full_report(gain_W(W, 1.5), 'alt A: gain x1.5')
full_report(lead_W(W, 0.1), 'alt B: lead 0.10s')
full_report(lead_W(W, 0.15), 'alt B: lead 0.15s')
full_report(Wm, 'alt C: quats x0.25')
# lead check: does the lead-compensated policy on obs_t better match the original policy on obs_{t+2} (true state) in the target?
def lead_match(Wl, k=2):
    Ol = O_tg[:, :-k].reshape(-1, 64); Ot2 = O_tg[:, k:].reshape(-1, 64)
    return np.abs(policy_act(Wl, Ol) - policy_act(W, Ot2)).mean()
print('mismatch to pi(obs_t+2): original %.3f, lead 0.10 %.3f, lead 0.15 %.3f' % (lead_match(W), lead_match(lead_W(W, 0.1)), lead_match(lead_W(W, 0.15))))
# sensitivity of re-route to d̂ estimate: halves of failing episodes
dA = np.mean([vecs[e] for e in [2, 4, 5, 11]], 0); dB = np.mean([vecs[e] for e in [12, 13, 14, 15]], 0)
print('cos(dA, dB) = %.4f' % cos(dA, dB))
for nm, dv in [('d from eps 2,4,5,11', dA), ('d from eps 12,13,14,15', dB)]:
    full_report(reroute_W(W, post_cols, dv, a_coef, b_coef, 1.0), nm)
```