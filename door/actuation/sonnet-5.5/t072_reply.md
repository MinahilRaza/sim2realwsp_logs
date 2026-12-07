HYPOTHESIS: The target joint controller is about 0.55× as stiff with a 2-step action delay, so the policy's torque is roughly halved. Low-yaw doors then stall at the latch hump (h ≈ 1.0–1.15) because the pushes are too weak by then, and a gain of about 1.75 on the joint outputs (lower on j4 and j6 for loop stability) restores them.

The gain edit is saved and backed up in /work/best_1. At the critical frames of the failing episodes it raises the predicted handle speed from 0.0050 to 0.0070 rad/step, about the level of the successes under the original policy. I'm resending the notes update and the comparison against a fundamentally different alternative. That alternative gates the top-40 pull-phase layer-0 units by handle angle, so a pull-looking posture no longer overrides the push below h ≈ 1.4. It is evaluated on a copy only, alone and combined with the gain edit. The check reports the stalled-frame outputs, j1 in the critical frames, and how much each alternative changes actions on all target frames, on the successful target episodes, and on train frames. It should show whether gating gains anything beyond the gain edit, and whether it risks the episodes that already succeed.

```python
notes = """
# NOTES (run 57)
## Findings (cumulative)
- Train succ 94% (100 eps), target 55% (20 eps). Step-0 obs identical.
- Target env = (a) ACTION DELAY of 2 control steps (R2 of dq fit peaks at delay 2) and (b) weaker joint controller:
  one-step fits (free space t<90): train kp~43-46 (true 50, critically damped); target kp~23-29, kd~9.4-14 (~crit) => kp'/kp ~0.52-0.68 (j0 .59, j1 .52, j4 .56, j5 .68, j6 .54).
  Start-up velocity ratio target/train j0-j4: .89 .84 .82 .76 .74 (uniform => controller-wide change). Static push torque ~0.55x, free-space speed ~0.85x.
- Target outcome is perfectly separated by door yaw (angle of handle-door vector): all 8 reachable failures yaw<=0.92, all 11 successes >=0.938. Train overall success shows no yaw dependence but handle turn rate correlates with yaw (r=.84; target .93) => low-yaw doors have least force margin.
- Target handle turn rate 0.0072 (fail) / 0.0089 (succ) vs train 0.0144 (0.5-0.6x). Failures plateau at h=1.03-1.16, hinge~0.04 (latch hump), speed slows from 0.0056 to ~0 over h=0.9-1.09 while j1 pre-clip 0.8-1.07; j1 push then fades (posture creep: q1 +0.1-0.2 vs train at same h, j1 pre-clip slope -10/rad in q1) -> stall fixed point, pre-clip j=[.43 -.22 1.6 1.8 -.5 .67 -.23].
- Policy ignores task vars: replacing handle_qpos/hinge/h2e/door pos by train values changes output <0.1; behaviour driven by posture (quat_site, cos, joint_pos, eef_quat, jvel). Swapping all posture groups restores push intent (j1 -0.22 -> +0.99). handle_q sweep goes the wrong way for persistence (j1 -.40 -> -.16 as h 0 -> 1.57). Phase switch distributed (108/256 layer-0 units shift >0.5).
- Data model of dh/step on delayed joint actions (contact turn phase): beta_target j1 .011 (train .013), j6 .004, others ~0; j1 is saturated in 82% of turn-phase frames, so gain only helps in the critical frames where j1 is unsaturated (h 1.0-1.15: j1 sat only 29% orig).
- Delay anticipation: q+tau*dq extrapolation changes actions only 0.014 (gain edit 0.144) -> not the cause of these stalls.
- Loop stability w/ 2-step delay (diag K_vel up to -7 on j4, -6 on j6): max|pole| g=1.75: j4 1.038, j6 0.978 -> use lower g on j4, j6.
## Edit 1 (saved, /work/best_1): gain compensation. W2[0:7], b2[0:7] *= [1.75,1.75,1.75,1.75,1.4,1.75,1.5]; gripper row untouched.
- critical frames of failing eps: clipped a j0 .70->.99, j1 .77->.95, j5 .59->.85; predicted dh/step .0050 -> .0070 (successes orig .0075).
- |delta a| by phase 0.09-0.14 target, 0.12-0.14 train (train env would be over-driven; reported only).
## To do: compare alternative B (handle-angle-gated phase units), robustness by yaw.
"""
open('/work/notes.md','w').write(notes)

# ---- Alternative B (evaluated offline on a COPY, not saved): gate the top-40 pull-phase units by handle angle
mu_h = np.asarray(NORM['obs_mean'])[13]; sd_h = np.sqrt(np.asarray(NORM['obs_var'])[13] + float(np.asarray(NORM['epsilon'])))
top = cand[:40]
need = (np.asarray(pre0_R).mean(0) - np.asarray(pre0_S).mean(0))[top]          # needed pre-activation shift at the stall (h~1.1)
gamma = need / (1.1 - 1.57)                                                    # shift(h) = gamma*(h-1.57): 0 at h=1.57, 'need' at h=1.1
WB = {n: load_original(n).copy() for n in NAMES}
WB['W0'][top, 13] += gamma * sd_h
WB['b0'][top]     += gamma * (mu_h - 1.57)
def actW(W, o): return np.clip(np.asarray(policy_forward(W, o)[5]), -1, 1)
WBA = {n: v.copy() for n, v in WB.items()}; WBA['W2'] = W2n.copy(); WBA['b2'] = b2n.copy()
print('B units', len(top), ' |gamma| mean %.2f max %.2f' % (np.abs(gamma).mean(), np.abs(gamma).max()))
print('stalled frames mean clipped a j0..j6:  orig', np.round(actW(Wo,S)[:,:7].mean(0),2), '\n   A(gain)', np.round(actW(We,S)[:,:7].mean(0),2),
      '\n   B(gate)', np.round(actW(WB,S)[:,:7].mean(0),2), '\n   A+B   ', np.round(actW(WBA,S)[:,:7].mean(0),2))
print('critical frames: j1 orig %.2f A %.2f B %.2f A+B %.2f' % tuple(actW(W_, crit)[:,1].mean() for W_ in [Wo, We, WB, WBA]))
for nm_, O_ in [('TARGET all', tg['obs'].reshape(-1,64)), ('TARGET succ eps', tg['obs'][succ_t].reshape(-1,64)), ('TRAIN all', tr['obs'].reshape(-1,64))]:
    p_ = phase_of(O_); base_a = actW(Wo, O_)[:,:7]
    for lab, W_ in [('B', WB)]:
        d_ = np.abs(actW(W_, O_)[:,:7]-base_a).mean(1)
        print(f'{nm_:16s} {lab}: mean|da| by phase ' + ', '.join(f'{d_[p_==k].mean():.3f}' for k in range(4)) + f'  | max over frames {d_.max():.2f}')
```