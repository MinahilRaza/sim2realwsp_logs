HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in world x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and, because the policy follows cube x with a gain of only about 0.57, shifts the grasp about 0.6–0.8 cm off-centre so that a fifth of grasps sit on the pad edge and slip.

The offset model explains the outcome in both environments: the grasp offset depends on cube x with nearly the same slope in training (0.44) and target (0.39), with the target intercept 7.9 mm lower, against 5.7 mm predicted from the tracking gain. Using pooled failure rates per offset bin, the model reproduces the current results (0.79 predicted against 16/20 in the target, 0.89 against 91/100 in training) and predicts about 0.89 in the target after the fix, with grasps beyond −25 mm falling from 20% to 1%. In the first layer, the target-minus-train pre-activation difference under the original weights aligns with the predicted bias direction (correlation 0.91, slope 0.92) and shrinks from 0.057 to 0.024 with the edit. The mean action gap in that window is not a clean test, though: by steps 2–39 the target arm has already moved in response to the biased reading, so the states are no longer matched and the edited policy rightly commands a correction there. I will repeat this check at step 0 only, where the true states are identical, and expect the edited gap to drop to the level of the sensor noise alone. I will also finish the robustness review over all 120 recorded episodes: how the edit changes actions per phase on clean training data, whether any actions newly saturate or the gripper command changes sign, and whether the change is uniform across episodes instead of concentrated in a few.

```python
ot, og = tr['obs'], tg['obs']
W = {n: load_original(n) for n in NAMES}; Wcur = current_weights()

# ---- clean internal check at step 0 (identical true state in matched episodes) ----
pre_tr0 = policy_forward(W, ot[:20, 0])[1]
pre_o0 = policy_forward(W, og[:, 0])[1]; pre_e0 = policy_forward(Wcur, og[:, 0])[1]
d_o, d_e = (pre_o0 - pre_tr0).mean(0), (pre_e0 - pre_tr0).mean(0)
pred = 0.010 * bias_dir
noise_floor = 0.003 * np.sqrt(((W['W0'][:, [0, 1, 2]] / sd[0:3] + W['W0'][:, [7, 8, 9]] / sd[7:10]) ** 2).sum(1)) / np.sqrt(20)
print('step 0, 20 matched episodes: per-unit mean pre-activation gap (target - train)')
print('  original: rms %.4f, correlation with predicted bias direction %.3f, slope %.3f' % (np.sqrt((d_o ** 2).mean()), np.corrcoef(d_o, pred)[0, 1], (d_o @ pred) / (pred @ pred)))
print('  edited  : rms %.4f   (expected from sensor noise alone, 20 samples: %.4f)' % (np.sqrt((d_e ** 2).mean()), np.sqrt((noise_floor ** 2).mean())))
a_tr0 = policy_act(W, ot[:20, 0])
print('  action gap to train at step 0, rms over episodes and actions: original %.4f -> edited %.4f' % (
    np.sqrt(((policy_act(W, og[:, 0]) - a_tr0) ** 2).mean()), np.sqrt(((policy_act(Wcur, og[:, 0]) - a_tr0) ** 2).mean())))
print('  mean action gap: original %s' % (policy_act(W, og[:, 0]) - a_tr0).mean(0).round(3))
print('                   edited   %s' % (policy_act(Wcur, og[:, 0]) - a_tr0).mean(0).round(3))

# ---- robustness review over all recorded situations ----
def review(o, lifted, label):
    O = o.reshape(-1, 60); ao, ae = policy_act(W, O), policy_act(Wcur, O)
    _, pre0o, h0o, _, h1o, outo = policy_forward(W, O); _, pre0e, h0e, _, h1e, oute = policy_forward(Wcur, O)
    L = lifted.astype(bool).reshape(-1); dist = np.linalg.norm(O[:, 7:10], axis=1)
    ph = {'reach': (dist > 0.08) & ~L, 'near': (dist <= 0.08) & ~L, 'lifted': L}
    print('\n%s: edited minus original' % label)
    for name, m in ph.items():
        v = ((0.05 * (ae - ao)[m][:, :7]) @ Jfit) * 1e3
        print('  %-7s n=%6d | cmd eef d(x,y,z) %s mm/step | a7 %+.3f | rms action change %.3f | a7 sign changed %.3f | newly saturated arm actions %.4f' % (
            name, m.sum(), v.mean(0).round(2), (ae - ao)[m][:, 7].mean(), np.sqrt(((ae - ao)[m] ** 2).mean()),
            (np.sign(ae[m][:, 7]) != np.sign(ao[m][:, 7])).mean(), ((np.abs(oute[m][:, :7]) >= 1) & (np.abs(outo[m][:, :7]) < 1)).mean()))
    print('  first-layer units: mean |tanh| original %.3f edited %.3f ; fraction saturated (|h0|>0.99) original %.4f edited %.4f' % (
        np.abs(h0o).mean(), np.abs(h0e).mean(), (np.abs(h0o) > 0.99).mean(), (np.abs(h0e) > 0.99).mean()))
    E = o.shape[0]; per_ep = np.sqrt(((ae - ao) ** 2).reshape(E, 500, 8).mean((1, 2)))
    print('  per-episode rms action change: min %.3f median %.3f max %.3f' % (per_ep.min(), np.median(per_ep), per_ep.max()))
review(og, tg['is_success'], 'TARGET recorded observations (20 episodes)')
review(ot, tr['is_success'], 'TRAINING recorded observations (100 episodes)')

# perceived cube x under the edit in each environment vs the range seen in training
print('\nperceived cube x (reading minus 10 mm): training env range %.1f..%.1f mm ; target env range %.1f..%.1f mm ; trained range %.1f..%.1f mm' % (
    (ot[:, 5, 0].min() - 0.01) * 1e3, (ot[:, 5, 0].max() - 0.01) * 1e3, (og[:, 3:60, 0].mean(1).min() - 0.01) * 1e3,
    (og[:, 3:60, 0].mean(1).max() - 0.01) * 1e3, ot[:, 5, 0].min() * 1e3, ot[:, 5, 0].max() * 1e3))
```