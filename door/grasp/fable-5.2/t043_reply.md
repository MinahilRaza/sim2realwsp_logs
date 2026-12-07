HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 lags or stalls on the handle while the policy, which reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The detector fires in exactly the target episodes with a finger-0 lag (5, 6, 7, 9, 14, 16, 18, 19), always 2.3-4.6 cm from the handle with the handle barely turned (at most 0.32 rad), and never in the 12 episodes without a lag. It covers both stall failures (ep5 for 455 steps, ep14 for 52) and the near-failure ep9, which was stuck for 323 steps and only opened at step 497. In those states the edited policy also commands the gripper firmly open (about -0.9 versus about -0.25 originally). The negative-handle leak in training is small: detector at most 0.25, action deviation at most 0.13 in successful episodes, and the larger values sit late in already-failed episodes 34 and 56. Next I want to check that the finger re-read share (0.29) is not a knife-edge, so I will look at which helper functions from earlier runs still exist in the kernel and recover the exact construction of the edit from the saved weights. A share recovered as a clean constant across all units, plus a W1 column that matches a single hidden shift, would confirm the notes describe the edit correctly.

```python
user_names = [k for k in list(globals().keys()) if not k.startswith('_') and k not in ('np', 'os', 'In', 'Out', 'exit', 'quit', 'get_ipython')]
import types
funcs = [k for k in user_names if isinstance(globals()[k], types.FunctionType)]
print('functions:', funcs)
others = [(k, type(globals()[k]).__name__, getattr(globals()[k], 'shape', None)) for k in user_names if not isinstance(globals()[k], (types.FunctionType, types.ModuleType))]
print('n other vars', len(others))
print([o for o in others][:150])
# recover share s from saved weights
W0o, W0c = np.asarray(W_orig['W0']), np.asarray(W_cur['W0'])
b0o, b0c = np.asarray(W_orig['b0']), np.asarray(W_cur['b0'])
rows = np.array([j for j in range(256) if j != 61])
ratio = W0c[rows, 61] / W0o[rows, 61]
print('ratio W0cur[:,61]/W0orig[:,61] (rows != 61): min %.4f max %.4f' % (ratio.min(), ratio.max()))
mean, var = np.asarray(NORM['obs_mean']), np.asarray(NORM['obs_var'])
eps = float(NORM['epsilon']); clip = float(NORM['clip_obs'])
std = np.sqrt(var + eps)
print('mean60 %.5f std60 %.5f | mean61 %.5f std61 %.5f | clip %.1f' % (mean[60], std[60], mean[61], std[61], clip))
s = 1 - ratio.mean()
pred60 = W0o[rows, 60] - s * W0o[rows, 61] * std[60] / std[61]
print('W0[:,60] matches mirrored transfer:', np.abs(pred60 - W0c[rows, 60]).max())
predb = b0o[rows] + s * W0o[rows, 61] * (-mean[60] - mean[61]) / std[61]
print('b0 matches:', np.abs(predb - b0c[rows]).max())
print('unit 61 row (W0cur[61]) nonzero cols:', np.nonzero(np.abs(W0c[61]) > 1e-9)[0], W0c[61][np.abs(W0c[61]) > 1e-9], 'b0[61]', b0c[61])
print('orig unit 61: W0 row norm %.3f, b0 %.3f' % (np.linalg.norm(W0o[61]), b0o[61]))
W1o, W1c = np.asarray(W_orig['W1']), np.asarray(W_cur['W1'])
b1o, b1c = np.asarray(W_orig['b1']), np.asarray(W_cur['b1'])
print('W1 col 61: orig norm %.3f new norm %.3f ; db1 norm %.3f ; corr(db1, W1c[:,61]) %.3f' % (np.linalg.norm(W1o[:, 61]), np.linalg.norm(W1c[:, 61]), np.linalg.norm(b1c - b1o), np.corrcoef(b1c - b1o, W1c[:, 61])[0, 1]))
```