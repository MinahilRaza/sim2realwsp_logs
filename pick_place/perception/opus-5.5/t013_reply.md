HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b ≈ (+0.015, +0.015, 0) m plus white noise (std ≈ 3 mm). milk_to_eef_pos is computed from the corrupted position, so the policy perceives the carton about 2 cm off its true location throughout the episode.

The boundary-crossing test is weak but consistent. The observed y at the first over-compartment step has a mean midpoint of 0.041 in training (13 cases) and 0.053 in the single target case, a shift of about 1.2 cm in the direction of the bias. I treat the bias as persistent; that is the natural reading for a sensor offset. Next I will build a corruption model from the measured statistics and apply it to the 100 training rollouts: milk_pos += b + n_t, m2e += R_t^T(b + n_t). Comparing the policy's actions on corrupted versus clean observations, split by phase (pre-grasp, holding, after place), shows how much the corruption distorts the intended actions. It also shows whether the distortion comes mainly through milk_pos or through m2e, and how much of it is due to bias versus noise. Large pre-grasp arm and gripper deviations from the bias would confirm that it causes the grasp failures.

```python
b_est = np.array([0.0148, 0.0150, -0.0002])
def corrupt(O, bias=b_est, noise=0.0, rng=None, which=('pos','m2e')):
    O = O.copy()
    sh = O.shape[:-1]
    err = np.broadcast_to(bias, sh+(3,)).copy()
    if noise>0: err = err + rng.normal(0, noise, sh+(3,))
    if 'pos' in which: O[...,7:10] += err
    if 'm2e' in which:
        q = O[...,52:56].reshape(-1,4)
        Rinv = Rot.from_quat(q).inv()
        O[...,0:3] += Rinv.apply(err.reshape(-1,3)).reshape(sh+(3,))
    # step 0: m2e is 0 in clean; target shows R^T err at step 0 -> keep as computed
    return O.astype(np.float32)
Otr = tr['obs']; Atr = tr['actions']; PHtr = tr['phases']
def act(W, O): return policy_act(W, O.reshape(-1,64)).reshape(O.shape[:-1]+(8,))
A_clean = act(W, Otr)
print('policy reproduces recorded train actions:', np.abs(A_clean-Atr).max())
A_tg_clean = act(W, tgo); print('reproduces target actions:', np.abs(A_tg_clean-tga).max())
# phase masks: pre-grasp = before first grasp; hold = grasp holds; post = after first place
fg = tr['phase_first_step'][:,1]; fp = tr['phase_first_step'][:,4]
T = np.arange(500)[None,:]
pre = T < np.where(fg>=0, fg, 500)[:,None]
hold = PHtr[:,:,1]
post = T > np.where(fp>=0, fp, 500)[:,None]
rng = np.random.default_rng(0)
for label, kw in [('bias both', dict()), ('bias pos only', dict(which=('pos',))), ('bias m2e only', dict(which=('m2e',))),
                  ('noise only', dict(bias=np.zeros(3), noise=0.003, rng=np.random.default_rng(0))),
                  ('bias+noise', dict(noise=0.003, rng=np.random.default_rng(0)))]:
    Ac = act(W, corrupt(Otr, **kw))
    d = np.abs(Ac-A_clean)
    print(f'{label:15s} pre arm {d[pre][:, :7].mean():.3f} grip {d[pre][:,7].mean():.3f} | hold arm {d[hold][:,:7].mean():.3f} grip {d[hold][:,7].mean():.3f} | post arm {d[post][:,:7].mean():.3f} grip {d[post][:,7].mean():.3f}')
print('mean |a| clean pre arm', np.abs(A_clean[pre][:,:7]).mean().round(3))
```