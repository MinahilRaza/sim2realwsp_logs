HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 80 compared the saved edit V4 with two variants on the self-consistency test (edited policy at the truly displaced state versus the original policy at its habitual state). V7 was worse in the early phases. V7v, which appears to add a joint-velocity term, was only marginally better than V4 (for example 0.134 versus 0.140 joint-action rms in the turn phase). That gain is too small to justify replacing an edit that is already saved and checked, so I intend to keep V4 unless a remaining check argues otherwise.

Since the conversation was restarted, I will first check which kernel variables survived and that `/work/edited` is identical to `/work/best_1`. I will also measure how often the normalised inputs hit the clip limit, because the edit acts on the clipped inputs and its equivalence to "original policy on a virtual observation" only holds where clipping is inactive. Finally I will re-measure the action change on recorded target and training observations. The hypothesis would be undermined if the saved edit did not command motion toward the latch axis on the target states, or if clipping were frequent enough to break the equivalence.

```python
import os, numpy as np
# 1. which of my variables survived the restart
mine = sorted(k for k in globals().keys() if not k.startswith('_'))
print(len(mine), 'globals;', [k for k in mine if k in ('build_general','G_from_A','A_v4','L4','c4','cf_obs','Qxy4','Qz4','LAM','tr','tg')])

# 2. saved edit vs best_1
for d in ('/work/edited', '/work/best_1'):
    print(d, sorted(os.listdir(d)))
for n in ('W0', 'b0'):
    a = np.load(f'/work/edited/{n}.npy'); b = np.load(f'/work/best_1/{n}.npy'); o = load_original(n)
    print(n, 'edited==best_1:', np.array_equal(a, b), '| max|edit-orig|', float(np.abs(a - o).max()), '| dtype', a.dtype, a.shape)

# 3. clipping of normalised inputs on recorded data
TR = np.load('/data/train_rollouts.npz', allow_pickle=True)
TG = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('NORM keys:', list(NORM.keys()) if hasattr(NORM, 'keys') else type(NORM))
clipv = float(NORM['clip_obs'])
names = {}
for k, s in OBS_FIELDS.items():
    for i in range(s.start, s.stop):
        names[i] = k
for lab, D in (('train', TR), ('target', TG)):
    O = D['obs'].reshape(-1, 64)
    raw = (O - NORM['obs_mean']) / np.sqrt(NORM['obs_var'] + NORM['epsilon'])
    frac = (np.abs(raw) >= clipv).mean(0)
    idx = np.where(frac > 0)[0]
    print(lab, 'clip_obs', clipv, '| fraction of states with any clipped input:', float((np.abs(raw) >= clipv).any(1).mean()))
    print('   clipped dims:', [(int(i), names[int(i)], round(float(frac[i]), 4)) for i in idx])

# 4. action change of the saved edit on recorded observations
Worig = {n: load_original(n) for n in NAMES}
Wed = current_weights()
for lab, D in (('train', TR), ('target', TG)):
    O = D['obs'].reshape(-1, 64)
    a0 = policy_act(Worig, O); a1 = policy_act(Wed, O)
    d = np.abs(a1 - a0)
    print(lab, 'mean |action change| per dim:', np.round(d.mean(0), 3), '| reproduces recorded actions (orig):', float(np.abs(a0 - D['actions'].reshape(-1, 8)).max()))
```