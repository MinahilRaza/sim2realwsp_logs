HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grip sites to the biased handle positions, displacing the grasp points by about 1 cm (robot0 blocked above handle0, closing on nothing, or marginal grasps that slip), while the noise alone is nearly harmless.

Run 12 compared the alternatives. Input-side compensation through b0 at full strength removes the systematic action error completely (mean |error| with bias only 0.038 → 0.000) and brings the rms error with bias + noise down to the noise floor (0.068 → 0.036); half or 1.5× strength leaves 0.019; a constant output offset in b2 leaves 0.015 and a second-layer offset in b1 leaves 0.010, because the bias effect is state-dependent after the first tanh. The pathway is spread over the whole first layer (top 10 units carry only 12% of the pre-activation shift, 35 units shift by more than 0.05), so compensating a few units is not enough (top-10: 0.029 left). In the training environment every compensation necessarily moves actions by about as much as the bias did in the target (rms 0.06), which is the price of correcting a sensor offset that the network cannot detect from a single observation. Before saving, I refine the bias estimate using a longer window: pot_quat is noise-free, so the pot is untouched as long as the quaternion equals its initial value, and there the true position is the matched initial position. I also check that the bias is the same in the first and second half of that window, measure the aiming displacement of both grip sites before contact (which should approach −1 cm in x relative to training if the servo story is right), and confirm the pot quaternion stays clean late in the episode.

```python
# untouched window from the noise-free quaternion
q_tg = obs_tg[:, :, sl('pot_quat')].astype(np.float64)
untouched = np.zeros((20, 500), bool)
for e in range(20):
    moved = np.abs(q_tg[e] - q_tg[e, 0]).max(1) > 1e-6
    first = np.argmax(moved) if moved.any() else 500
    untouched[e, :first] = True
print('untouched steps per target episode:', untouched.sum(1).tolist())
true0 = pp_tr[jm][:, 0]                                    # true initial pot position (same initial state)
errs = (pp_tg - true0[:, None, :])[untouched]
print('n = %d  bias = %s  se = %s  noise std = %s' % (len(errs), np.round(errs.mean(0), 5), np.round(errs.std(0) / np.sqrt(len(errs)), 5), np.round(errs.std(0), 5)))
# first vs second half of each untouched window
h1_, h2_ = [], []
for e in range(20):
    n = untouched[e].sum(); ee = pp_tg[e, :n] - true0[e]
    h1_.append(ee[: n // 2]); h2_.append(ee[n // 2:])
h1_, h2_ = np.concatenate(h1_), np.concatenate(h2_)
print('bias first half of window:', np.round(h1_.mean(0), 5), ' second half:', np.round(h2_.mean(0), 5))
# was the train pot also untouched in these windows? (check that 'true0' is valid: train pot static while its quat constant)
q_trm = obs_tr[jm][:, :, sl('pot_quat')].astype(np.float64)
chk = []
for e in range(20):
    moved = np.abs(q_trm[e] - q_trm[e, 0]).max(1) > 1e-6
    first = np.argmax(moved) if moved.any() else 500
    chk.append(np.abs(pp_tr[jm[e], :first] - pp_tr[jm[e], 0]).max())
print('train: max pot displacement while quaternion unchanged: %.5f m' % max(chk))
bx_hat = float(errs.mean(0)[0])

# aiming displacement before contact: true (debiased) gripper->handle in target minus train, both robots
for t in (10, 15, 18, 20, 22):
    ok = untouched[:, t] & np.array([np.abs(q_trm[e, t] - q_trm[e, 0]).max() < 1e-6 for e in range(20)])
    d = []
    for r in (0, 1):
        g_t = obs_tg[:, t-1:t+2, sl(f'gripper{r}_to_handle{r}')].astype(np.float64).mean(1) - bias   # 3-step mean to reduce noise
        g_r = obs_tr[jm][:, t-1:t+2, sl(f'gripper{r}_to_handle{r}')].astype(np.float64).mean(1)
        d.append((g_t - g_r)[ok])
    print(f't={t:2d} (n={ok.sum()}): true g0 target-train mean {np.round(d[0].mean(0)*1000, 1)} mm (se {np.round(d[0].std(0)/np.sqrt(ok.sum())*1000, 1)}) | g1 {np.round(d[1].mean(0)*1000, 1)} mm (se {np.round(d[1].std(0)/np.sqrt(ok.sum())*1000, 1)})')

# pot quaternion clean late in episode?
for name, obs in (('train', obs_tr[jm]), ('target', obs_tg)):
    d2 = np.diff(obs[:, 300:, sl('pot_quat')].astype(np.float64), 2, axis=1)
    print(name, 'std of 2nd difference of pot_quat t>=300:', np.round(d2.std((0, 1)), 6))
# noise-only mean shift of actions (second-order effect)
print('mean action shift from noise only (train states): max |mean| = %.4f' % np.abs((an - a0).mean(0)).max())
```