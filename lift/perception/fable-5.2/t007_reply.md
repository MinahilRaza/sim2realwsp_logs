HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; since the policy servoes on the reading, its gripper stops about 1 cm too far in +x, which moves a fifth of the grasps to the edge of the finger pads (true x offset beyond −2.5 cm) where the cube is only pinched and later slips, while the noise adds little because the policy's commands already dither just as much in training.

The grasp-offset analysis supports the bias as the main cause. The true x offset at lift averages −0.66 cm in training and −1.45 cm in the target, a shift of about 0.8 cm with the same spread (0.97 vs 0.94 cm), so the share of grasps beyond −2.5 cm rises from 1% to 20%. That region fails the same way in both environments: 1 of 1 training grasps and 4 of 4 target grasps there are dropped, all with a finger gap near 2 cm instead of 4 cm. Command jitter while holding is practically identical between environments (arm step-to-step change 0.76 vs 0.73, gripper sign flips 0.37 vs 0.37), so the noise does not visibly add jitter. Before designing the fix I want to quantify the noise effect directly with forward passes: add synthetic bias only, noise only, and both to clean training observations and measure the mean shift and spread of each action per task phase, against the policy's natural step-to-step variation. I will also compute, for each first-layer unit, how large the bias and noise are in pre-activation units, to see which units carry them. If the bias produces a consistent action shift and the noise only a zero-mean spread small relative to the natural dither, a bias correction alone is justified.

```python
W = {n: load_original(n) for n in NAMES}
mu, var, eps, clipv = NORM['obs_mean'], NORM['obs_var'], float(NORM['epsilon']), float(NORM['clip_obs'])
sd = np.sqrt(var + eps)
print('clip_obs', clipv, 'eps', eps)
print('normalisation std: cube_pos', sd[0:3], ' g2c', sd[7:10], ' eef', sd[45:48])
print('normalisation mean: cube_pos', mu[0:3], ' g2c', mu[7:10], ' eef', mu[45:48])
print('bias in normalised units: cube_x %.3f, g2c_x %.3f ; noise sigma in normalised units: cube %s g2c %s' % (
    0.01 / sd[0], 0.01 / sd[7], (0.003 / sd[0:3]).round(3), (0.003 / sd[7:10]).round(3)))

# fraction of clipped normalised inputs (does clipping interfere with a linear correction?)
xt = normalize(ot.reshape(-1, 60)); xg = normalize(og.reshape(-1, 60))
print('fraction of normalised inputs at clip: train %.5f target %.5f ; for cube/g2c columns: train %.6f target %.6f' % (
    (np.abs(xt) >= clipv - 1e-6).mean(), (np.abs(xg) >= clipv - 1e-6).mean(),
    (np.abs(xt[:, [0, 1, 2, 7, 8, 9]]) >= clipv - 1e-6).mean(), (np.abs(xg[:, [0, 1, 2, 7, 8, 9]]) >= clipv - 1e-6).mean()))

# first-layer: per-unit pre-activation shift from bias and per-unit noise std
W0 = W['W0']
Jx = W0[:, [0, 1, 2]] / sd[0:3] + W0[:, [7, 8, 9]] / sd[7:10]       # d pre0 / d (cube reading error) per metre, per axis
shift_bias = Jx[:, 0] * 0.010
s_noise = 0.003 * np.sqrt((Jx ** 2).sum(1))
print('\nper-unit pre0 shift from 1 cm x bias: mean|.| %.3f  max %.3f  #units > 0.2: %d' % (np.abs(shift_bias).mean(), np.abs(shift_bias).max(), (np.abs(shift_bias) > 0.2).sum()))
print('per-unit pre0 noise std from 3 mm noise: mean %.3f  max %.3f  #units > 0.2: %d' % (s_noise.mean(), s_noise.max(), (s_noise > 0.2).sum()))
print('per-axis rms sensitivity (pre0 per mm): x %.4f y %.4f z %.4f' % tuple(np.sqrt((Jx ** 2).mean(0)) * 1e-3))
print('split of x sensitivity: via cube_pos column rms %.4f/mm, via g2c column rms %.4f/mm' % (
    np.sqrt(((W0[:, 0] / sd[0]) ** 2).mean()) * 1e-3, np.sqrt(((W0[:, 7] / sd[7]) ** 2).mean()) * 1e-3))

# forward-pass experiment on clean training observations
rng = np.random.default_rng(0)
lifted = tr['is_success'].astype(bool)
tt = np.arange(500)[None, :].repeat(100, 0)
d = np.linalg.norm(ot[..., 7:10], axis=2)
phases = {'reach (d>8cm)': (d > 0.08) & ~lifted, 'near (d<8cm, not lifted)': (d <= 0.08) & ~lifted, 'lifted': lifted}
O = ot.reshape(-1, 60)
A0 = policy_act(W, O)
def corrupt(O, bias, sigma, rng):
    e = np.zeros((len(O), 3)); e[:, 0] += bias
    if sigma > 0: e += rng.normal(0, sigma, size=e.shape)
    O2 = O.copy(); O2[:, 0:3] += e; O2[:, 7:10] += e
    return O2
A_b = policy_act(W, corrupt(O, 0.010, 0.0, rng))
A_n = np.stack([policy_act(W, corrupt(O, 0.0, 0.003, rng)) for _ in range(8)])
A_bn = np.stack([policy_act(W, corrupt(O, 0.010, 0.003, rng)) for _ in range(8)])
nat = np.abs(np.diff(tr['actions'], axis=1))
print('\naction index:            a0     a1     a2     a3     a4     a5     a6     a7(grip)')
for name, m in phases.items():
    mf = m.reshape(-1)
    print('\n%s  (n=%d)' % (name, mf.sum()))
    print('  bias only : mean shift', (A_b - A0)[mf].mean(0).round(3))
    print('  bias only : rms change', np.sqrt(((A_b - A0)[mf] ** 2).mean(0)).round(3))
    print('  noise only: mean shift', (A_n - A0)[:, mf].mean((0, 1)).round(3))
    print('  noise only: rms change', np.sqrt(((A_n - A0)[:, mf] ** 2).mean((0, 1))).round(3))
    print('  bias+noise: mean shift', (A_bn - A0)[:, mf].mean((0, 1)).round(3))
    print('  natural step-to-step |change| (train)', nat[m[:, 1:] & m[:, :-1]].mean(0).round(3))
    print('  a7 sign flipped by: bias %.3f  noise %.3f' % ((np.sign(A_b[mf, 7]) != np.sign(A0[mf, 7])).mean(),
                                                         (np.sign(A_n[:, mf, 7]) != np.sign(A0[mf, 7])).mean()))
```