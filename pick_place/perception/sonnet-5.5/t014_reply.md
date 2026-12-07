HYPOTHESIS: The target corrupts only the carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in both milk_pos and milk_to_eef_pos). The policy therefore centres its grasp on a phantom carton 2.1 cm away, pushes or knocks the real carton, and fails to grasp or lift.

At the first sustained gripper close, in the 10 episodes where the carton was still unmoved in both environments, the real carton sat at (−1.54, −1.24, −0.8) cm relative to the gripper compared with training. That is the predicted −b = (−1.49, −1.50, 0) cm, so the hand goes exactly where the phantom carton is. In several target failures (seeds 1, 8, 18, 24, 26, 31) the carton had already been displaced 5-14 cm before the sustained close, so the off-target approach knocks it. I'm recording these findings in /work/notes.md. Then I'll build the counterfactual "target sensor" on all 100 training rollouts: add b + n to milk_pos and R_t^T (b + n) to milk_to_eef_pos, using the exact model. I'll measure how much the actions change by phase, separately for bias only, noise only, and each pathway. That tells me which components a fix must undo.

```python
notes = """# Notes (policy repair, target env)
## Diagnosis (runs 1-13)
- Target obs corruption, physics unchanged: milk_pos_obs = true + b + n_t ; milk_to_eef_pos_obs = clean + R_t^T (b + n_t)
  (R_t = current eef_quat rotation). b = (+0.0149, +0.0150, -0.0001) m world, constant across episodes (spread 0.5 mm),
  n_t white (lag-1 autocorr ~0), std ~3 mm per axis. Model reproduces target m2e at rest to 1e-4 m (run 10).
- Clean robosuite formula: m2e[t] = R_t^T (milk_pos[t-1] - eef_pos[t]) (exact on train).
- Joint obs identical at step 0; other fields uncorrupted.
- Reach-flag (true distance) agrees 97.8% with debiased milk pos vs 92.4% raw -> carton physically unmoved (run 6).
- At first sustained gripper close, true carton-eef shifted by (-1.54,-1.24) cm vs train (pred -b) -> grasp aims at phantom carton.
- W0 sensitivity per metre: m2e (84,108,40) >> milk_pos (26,12,40). Gripper yaw at grasp -40 deg (10-90%: -63..-21), tilt ~30 deg
  -> m2e bias in gripper frame varies with orientation.
"""
open('/work/notes.md','w').write(notes)

rng = np.random.default_rng(0)
Otr = tr['obs']; Atr = tr['actions']
def perturb(O, b, noise_std=0.0, rng=None, which=('mp','m2e')):
    O2 = O.copy()
    shp = O.shape[:-1]
    p = np.broadcast_to(b, shp+(3,)).copy()
    if noise_std>0: p = p + rng.normal(0, noise_std, shp+(3,))
    if 'mp' in which: O2[...,7:10] += p
    if 'm2e' in which:
        R = Rot.from_quat(O[...,F['eef_quat']].reshape(-1,4))
        O2[...,0:3] += R.inv().apply(p.reshape(-1,3)).reshape(shp+(3,))
    return O2
W = current_weights()
def act(Wd, O):
    return policy_act(Wd, O.reshape(-1,64)).reshape(O.shape[:-1]+(8,))
A0 = act(W, Otr)
print('policy reproduces recorded train actions:', np.abs(A0-Atr).max())
bvec = np.array([0.0149, 0.0150, 0.0])
# phase masks for train: pre-grasp (before first grasp), grasp-held, later
fg = tr['phase_first_step'][:,1]
t_idx = np.arange(500)[None,:]
pre = t_idx < np.where(fg>0, fg, 500)[:,None]
for label, kw in [('bias both',dict(which=('mp','m2e'))),('bias mp only',dict(which=('mp',))),('bias m2e only',dict(which=('m2e',)))]:
    A1 = act(W, perturb(Otr, bvec, **kw))
    d = np.abs(A1-A0)
    print(label, 'mean|da| pre-grasp joints', d[pre][:,:7].mean().round(4), 'post', d[~pre][:,:7].mean().round(4), 'gripper pre', d[pre][:,7].mean().round(4))
A1 = act(W, perturb(Otr, np.zeros(3), 0.003, rng))
d = np.abs(A1-A0)
print('noise only', 'pre joints', d[pre][:,:7].mean().round(4), 'post', d[~pre][:,:7].mean().round(4), 'gripper pre', d[pre][:,7].mean().round(4))
```