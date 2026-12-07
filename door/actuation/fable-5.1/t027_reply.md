HYPOTHESIS: The policy's phase/progress cue is a posture coordinate s (eef tilt + shoulder/elbow swivel) that tracks task progress in training; in the target, compliant/latent actuation drives s to ≈ +8 during the handle turn (beyond the open-door value), so the policy acts as if the door were open and stops pushing the handle before the latch releases.

The re-routed policy keeps a[1] ≈ 0.9-1.0 and a[0] ≈ 1.0 all the way through the former stall in every failing episode (original decays to ≈ 0), changes the successful target episodes' release/open actions by only 0.06/0.04, and the residual posture deviation after removing d̂ is ≤ 1.5σ in all 20 target episodes, so one direction captures the confound. The top-gain hidden units (49, 45, 54, 157, 122, …) shift their pre-activations by 2-3 at the stall, which explains the distributed flipping seen earlier. I will now save this edit (W0 and b0 only), record notes, keep a copy in /work/best_1, and verify the saved tensors reproduce the forward-pass numbers; afterwards I will quantify the alternatives (output gain ×1.25/×1.5, velocity-lead compensation, quaternion attenuation) on the same checks for the comparison.

```python
import shutil, json
save_edit('W0', W_rr['W0']); save_edit('b0', W_rr['b0'])
print('edited tensors:', edited())
Wc = current_weights()
chk = policy_act(Wc, Ost).mean(0).round(2); print('reload check stall actions', chk)
print('max |W0 change| %.3f, max |b0 change| %.3f, frac W0 entries changed %.3f' % (np.abs(Wc['W0'] - W['W0']).max(), np.abs(Wc['b0'] - W['b0']).max(), (np.abs(Wc['W0'] - W['W0']) > 1e-9).mean()))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited', f), '/work/best_1/')
np.save('/work/d_fail.npy', d_fail); np.save('/work/mu_ref.npy', mu_ref); json.dump(dict(a_coef=float(a_coef), b_coef=float(b_coef), z_ha_ref=float(z_ha_ref), z_hi_ref=float(z_hi_ref)), open('/work/reroute_params.json', 'w'))
notes = """# Notes (door policy repair)
## Diagnosis
- Target env: same initial states as train eps 0-19. Arm does not move for first 2 steps (qvel=0 exactly), then first-step response 0.64x and steady-state speed 0.8x of training (consistent with 2-step command latency + weaker/slower joint controller, e.g. kp~32 vs 50 critically damped). Reach 1.5x slower, successes open at t=256-355 vs 165-225.
- 8 new failures (eps 2,4,5,11,12,13,14,15; ep 9 fails in both): handle stalls at 1.03-1.16 rad (latch releases at ~1.22-1.27 in training), hinge 0.04.
- Mechanism: during the turn the arm posture drifts (joint0 +, joint2 -, joint1 +, joint5 +, eef tilt quat_site[2] -0.007 -> -0.09), eef position stays on the handle arc (redundancy drift under contact). Posture coordinate s = d_hat.(x_post - mu_ref) (29 normalised posture inputs: joint_pos, cos, sin, eef_quat, eef_quat_site) tracks task progress in training: approach -6.5, turn -5 -> 0, release +0.8..+2.2, open +1.4..+3.6. Target stall: s = +8.4 (direction consistent across failing eps, cos>0.994). Policy reads s as 'door open -> pull/hold' and drops a[1] (0.99 -> 0.1), a[0] 0.83 -> 0.54. hinge/handle angles themselves have almost no effect on a[1] in the original net (counterfactual delta 0.08).
- Early-turn commands identical in train / target succ / target fail => drift comes from the plant, not from different effort.
## Edit (saved, copy in /work/best_1): 're-route' first layer
- W0[:, posture] <- W0[:, posture](I - d d^T) (remove sensitivity along drift/progress direction d_hat)
- W0[:, handle_qpos] += g*a_coef (2.621), W0[:, hinge_qpos] += g*b_coef (0.492), b0 += g*(d.mu_ref - a*z_ha_ref - b*z_hi_ref), g = W0[:,posture] d_hat. s_hat matches phase means of s (turn start -5.06, open +3.6).
- Offline checks: training per-phase MAE approach 0.040 / turn 0.049 / release 0.062; open-phase a1 -0.12 (orig -0.05) => holding preserved. Target stall actions [0.98 0.92 0.80 0.99 -0.70 0.89 0.14 0.60] vs training turn ref [0.83 0.99 0.68 0.82 -0.13 0.44 0.10 0.03]; a1 stays ~1 through the stall in all failing eps. Target succ eps: turn MAE 0.027, release 0.063, open 0.040.
## Alternatives considered
- quats x0.25 attenuation: stall a1 0.63 but hybrid action (a4 -0.95), training MAE 0.1-0.13, open-phase a1 +0.21 (weakens holding).
- full projection w/o re-route: stall a1 0.99 but open-phase a1 +0.41 (loses door-hold cue), release MAE 0.24.
- output gain / lead compensation: do not change the stall actions (a1 stays ~0.1; velocities ~0 at stall).
"""
open('/work/notes.md', 'w').write(notes); print('notes written')
```