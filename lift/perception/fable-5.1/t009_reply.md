HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1 cm x-bias, 3 mm white noise); the policy centres its grasp on the biased reading, so the true cube sits ~1 cm further in −x than it learned to hold it, producing edge/diagonal grasps (finger gap 6.2 cm instead of 3.8 cm in the two worst episodes) that the oscillating arm shakes loose.

The hold-phase data make the mechanism concrete: the policy's learned set point has the cube ≈0.8 cm in −x of the grip site; in the target the true offset (observed − 1 cm) averages −1.3 cm, and the two episodes that dropped the cube early (0, 10) were held at −2.9 cm with a finger joint value of 0.0088 (a 6.2 cm gap, i.e. the cube pinched across its diagonal, not flat on the pads). Episode 11 was held flat (0.021) but off-centre and still slipped; the one training episode with such a grasp (15, finger 0.012) also held only 254 steps. Now I will localise the effect causally with counterfactual forward passes on the clean training observations: add +1 cm to cube_x and g2c_x and measure how the actions change per phase, then test the proposed first-layer bias correction (b0 ← b0 − W0[:,0]·0.01/σ0 − W0[:,7]·0.01/σ7) for exactness, and quantify the action jitter produced by 3 mm noise so I can judge whether a second edit against the noise is needed.

```python
W = {n: load_original(n) for n in NAMES}
mean, var, eps_, clipv = NORM['obs_mean'], NORM['obs_var'], float(NORM['epsilon']), float(NORM['clip_obs'])
std = np.sqrt(var + eps_)
print('clip_obs', clipv, 'std cube_pos', std[0:3], 'std g2c', std[7:10], 'mean cube', mean[0:3], 'mean g2c', mean[7:10])
# how far are normalized inputs from clipping?
xn = normalize(obs_tg.reshape(-1,60)); print('max |x| per cube input (target):', np.abs(xn[:,[0,1,2,7,8,9]]).max(axis=0))
def act(Wd, O): return policy_act(Wd, O.reshape(-1,60)).reshape(O.shape[0], O.shape[1], 8)
shift = np.zeros(60); shift[0]=0.01; shift[7]=0.01
A_clean = act(W, obs_tr[:20]); A_bias = act(W, obs_tr[:20]+shift)
d = A_bias - A_clean
phases = {'reach(0-80)':slice(0,80), 'grasp(80-120)':slice(80,120), 'hold(150-450)':slice(150,450)}
for ph, sl in phases.items():
    print(ph, 'mean dA:', d[:,sl].mean(axis=(0,1)).round(3), ' rms dA:', np.sqrt((d[:,sl]**2).mean(axis=(0,1))).round(3), ' rms A:', np.sqrt((A_clean[:,sl]**2).mean(axis=(0,1))).round(2))
# noise sensitivity: 3mm noise on cube_pos & g2c (same realization)
rng = np.random.default_rng(0)
n = rng.normal(0, 0.0029, size=obs_tr[:20].shape[:2]+(3,))
On = obs_tr[:20].copy(); On[...,0:3]+=n; On[...,7:10]+=n
dn = act(W, On) - A_clean
for ph, sl in phases.items():
    print(ph, 'noise rms dA:', np.sqrt((dn[:,sl]**2).mean(axis=(0,1))).round(3))
```