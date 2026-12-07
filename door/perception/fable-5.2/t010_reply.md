HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy aims 1 cm away from the real handle, stalls about 5 cm short of it along the door normal, and never turns it in about a third of episodes.

Run 9 gives the scale of each error in the policy's own input units. The 1 cm bias is 0.28 normalised units on handle_pos x and 0.56 on handle_to_eef_pos x, and none of the six handle inputs come near the clip limit of 10 (largest magnitude 4.8), so a first-layer bias correction would be exact, not approximate. The noise is much smaller in effect: on clean training states it produces zero-mean action jitter of at most 0.08 per step with a mean shift under 0.003, so it does not push the arm in any consistent direction. I now want direct closed-loop evidence that the bias is what displaces the gripper. If the policy regulates the observed handle offset, then in the target the gripper should sit about 1 cm further along +x relative to the true handle than in the matched training episode during the approach. I will also measure how much the gripper position actually jitters at high frequency in the target, to check that the noise is filtered out by the arm.

```python
eeT = fld(O_tg, 'eef_pos').astype(np.float64); eeR = fld(O_tr, 'eef_pos').astype(np.float64)
v_true_tg = pred_tg - eeT; v_obs_tg = fld(O_tg, 'handle_to_eef_pos').astype(np.float64); v_tr = pred_tr[:20] - eeR[:20]
print('matched episodes, approach phase: mean over episodes of (true handle - eef) [x y z]')
for a, b in [(0, 1), (20, 30), (40, 50), (55, 65), (65, 75), (75, 85)]:
    dt_true = (v_true_tg[:, a:b] - v_tr[:, a:b]).mean((0, 1)); dt_obs = (v_obs_tg[:, a:b] - v_tr[:, a:b]).mean((0, 1))
    print(f'  steps {a:2d}-{b:2d}: train {v_tr[:, a:b].mean((0, 1)).round(4)}  target TRUE-train {dt_true.round(4)}  target OBSERVED-train {dt_obs.round(4)}')
# per episode at steps 70-80
print('\nper-episode (TRUE handle - eef) target minus train, steps 70-80, with target outcome:')
dd = (v_true_tg[:, 70:80] - v_tr[:, 70:80]).mean(1)
for e in range(20):
    print(f'  ep {e:2d} succ_tg {int(tg["success"][e])} succ_tr {int(tr["success"][e])}  d = {dd[e].round(4)}   yaw {yaw[e]:.3f}')

# high-frequency eef jitter: deviation from 5-step centred moving average
def hf(x):
    k = np.ones(5) / 5; sm = np.apply_along_axis(lambda s: np.convolve(s, k, mode='valid'), 1, x)
    return x[:, 2:-2] - sm
for name in ('eef_pos', 'joint_pos'):
    a = hf(fld(O_tr[:20], name).astype(np.float64)); b = hf(fld(O_tg, name).astype(np.float64))
    print(f'\n{name}: rms deviation from 5-step moving average  train {np.sqrt((a ** 2).mean()):.6f}  target {np.sqrt((b ** 2).mean()):.6f}')
    print(f'   steps 0-60 only: train {np.sqrt((a[:, :60] ** 2).mean()):.6f}  target {np.sqrt((b[:, :60] ** 2).mean()):.6f}')
```