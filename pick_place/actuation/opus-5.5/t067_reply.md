HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel cues (keep the gripper open while travelling, arm damping), and the finger-feedback brake reacts too late through the delay, so tentative closing pulses become near-full closes that push or topple the carton.

The comparison is now clear across fix families. Output-gain scaling (joint rows ×1.4) does nothing for the gripper outcome (narrow arrivals 60 vs 57), as expected with saturated actions. A gripper-bias shift (−0.3) helps a little (57 → 49). The joint-position predictor adds nothing measurable, so the arm reads its position mostly from other inputs. vel ×1.4 + finger-position predictor stays best on all target-stiffness plants (24/6/27 narrow at delays 2/1/3). Before saving, I want unit-level evidence that the edit restores the policy's own cue rather than just shifting outputs. On recorded closing-window states I will find the layer-1 units through which the joint_vel rescale changes a7 most. I will then compare their activations in train (original weights), target (original) and target (edited). If target-original activations are shifted away from train and the edit moves them back toward train levels, the "miscalibrated velocity reading" mechanism is confirmed at the unit level. If the edit pushes them past or orthogonal to train levels, it is acting as an override instead.

```python
_, _, h0_r, _, h1_r, out_r = policy_forward(W, Sr)
_, _, h0_g, _, h1_g, out_g = policy_forward(W, Sg)
_, _, h0_ge, _, h1_ge, out_ge = policy_forward(QP, Sg)
w7 = W['W2'][7]
contrib_edit = ((h1_ge - h1_g) * w7).mean(0)          # per-unit contribution to mean a7 change from the edit (target states)
contrib_env = ((h1_g.mean(0) - h1_r.mean(0)) * w7)     # per-unit contribution to a7 difference target vs train (orig weights)
top = np.argsort(-np.abs(contrib_edit))[:12]
print('a7 mean: train-orig %.2f  target-orig %.2f  target-edit %.2f' % (out_r[:, 7].mean(), out_g[:, 7].mean(), out_ge[:, 7].mean()))
print('total edit contribution %.3f; top-12 share %.2f' % (contrib_edit.sum(), contrib_edit[top].sum() / contrib_edit.sum()))
print('unit  w7     h1 train  h1 tgt-orig  h1 tgt-edit  edit->a7  env->a7')
for u in top:
    print('%4d %6.2f   %7.3f    %7.3f      %7.3f    %7.3f   %7.3f' % (u, w7[u], h1_r[:, u].mean(), h1_g[:, u].mean(), h1_ge[:, u].mean(), contrib_edit[u], contrib_env[u]))
gap_before = np.abs(h1_g.mean(0) - h1_r.mean(0))[top].mean(); gap_after = np.abs(h1_ge.mean(0) - h1_r.mean(0))[top].mean()
print('mean |h1 - train| over top units: before %.3f after %.3f' % (gap_before, gap_after))
# layer-0: units with largest joint_vel input weight share
vel_share = np.abs(W['W0'][:, 35:42]).sum(1) / np.abs(W['W0']).sum(1)
dh0 = np.abs(h0_ge - h0_g).mean(0); top0 = np.argsort(-dh0)[:8]
print('layer0 units most changed:', top0, ' vel-weight share:', np.round(vel_share[top0], 2), ' mean|dh0|:', np.round(dh0[top0], 3))
```