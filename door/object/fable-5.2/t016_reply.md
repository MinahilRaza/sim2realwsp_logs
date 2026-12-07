HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 15 confirms the helpers are present and that the policy reproduces the recorded actions in both environments to 3e-8, so forward passes are a faithful model of the controller. The normalisation table matters for the design: door_pos has very small sigma (0.0065 in x, 0.0001 in z), so any correction that moves the perceived door position would push those inputs far out of range, whereas handle_to_eef_pos and door_to_eef_pos have sigmas of 2-5 cm. Now I will measure which input pathway sets the hand placement. On training states, split by task phase, I shift each group of position inputs by 2 cm along the lever, the door normal and vertical, and compare the action change with the reference response to a consistent whole-door shift. If the handle_to_eef_pos pathway alone reproduces most of the reference response, an edit on those columns of W0 is the right lever to pull.

```python
obs_tr = TR['obs']; N = 100
# per-state geometry
LEV = np.zeros((N, 500, 3)); UH = np.zeros((N, 500, 3)); NRM = np.zeros((N, 500, 3))
for i in range(N):
    Rw = handle_frames(TR, i)                      # handle frame -> world (includes q rotation)
    LEV[i] = Rw[:, :, 0]                           # lever direction (rotates with q)
    NRM[i] = Rw[:, :, 1]                           # door normal (into door)
    o = obs_tr[i]; v = o[0, 3:6] - o[0, 0:3]; psi = np.arctan2(v[1], v[0]) - PHI0 + o[:, 6]
    UH[i] = np.c_[np.cos(psi), np.sin(psi), np.zeros(500)]
q_all = obs_tr[:, :, 13]; h_all = obs_tr[:, :, 6]; d_all = np.linalg.norm(obs_tr[:, :, 10:13], axis=-1)
phases = {
    'approach (d>0.04,|q|<0.05)': (d_all > 0.04) & (np.abs(q_all) < 0.05) & (h_all < 0.02),
    'turn (0.1<q<1.4,h<0.05)': (q_all > 0.1) & (q_all < 1.4) & (h_all < 0.05),
    'pull (0.05<h<0.3)': (h_all > 0.05) & (h_all < 0.3),
    'hold (h>0.3)': (h_all > 0.3),
}
SLS = {'HP': slice(3, 6), 'H2E': slice(10, 13), 'DP': slice(0, 3), 'D2E': slice(7, 10), 'EEF': slice(49, 52)}
def perturb(obs, delta, groups):
    o = obs.copy()
    for g in groups:
        if g == 'EEF': o[:, SLS[g]] -= delta
        elif g == 'DP': o[:, 0:2] += delta[:, 0:2]          # never touch door z (sigma 1e-4)
        else: o[:, SLS[g]] += delta
    return o
combos = {'door moved (HP+H2E+DP+D2E) [reference]': ['HP', 'H2E', 'DP', 'D2E'],
          'H2E only': ['H2E'], 'HP only': ['HP'], 'HP+H2E': ['HP', 'H2E'], 'D2E only': ['D2E'], 'DP only': ['DP'],
          'H2E+D2E': ['H2E', 'D2E'], 'H2E+D2E+EEF (robot moved)': ['H2E', 'D2E', 'EEF'], 'EEF only': ['EEF']}
MAG = 0.02
def raw_out(Wd, obs): return policy_forward(Wd, obs)[5]
for pname, mask in phases.items():
    idx = np.argwhere(mask)
    rs = np.random.default_rng(0); sel = idx[rs.choice(len(idx), min(3000, len(idx)), replace=False)]
    O = obs_tr[sel[:, 0], sel[:, 1]]
    base = raw_out(W, O)
    print(f'\n=== phase {pname}: n={len(idx)} (sampled {len(sel)})')
    for dname, DIR in (('lever dir', LEV), ('door normal', NRM), ('world z', None)):
        dvec = DIR[sel[:, 0], sel[:, 1]] if DIR is not None else np.tile([0, 0, 1.0], (len(sel), 1))
        delta = MAG * dvec
        ref = None
        line = f'  shift 2cm along {dname}:'
        for cname, groups in combos.items():
            da = raw_out(W, perturb(O, delta, groups)) - base
            if ref is None: ref = da
            # projection coefficient of da on ref (how much of the reference response is reproduced) and residual
            coef = (da * ref).sum() / (ref * ref).sum()
            cos = (da * ref).sum() / np.sqrt((da * da).sum() * (ref * ref).sum())
            line += f'\n      {cname:42s} |da| rms {np.sqrt((da**2).sum(1).mean()):.3f}  proj-on-ref {coef:5.2f}  cos {cos:5.2f}'
        print(line)
```