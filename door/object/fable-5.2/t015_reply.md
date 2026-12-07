HYPOTHESIS: The target handle lever is a scaled-down version of the training lever (about 70%: it ends about 20 mm before the handle site instead of 25 mm beyond it, and is a few millimetres lower on top), while handle_pos still reports the old site; the policy aims its palm at the site, so in target it only catches the lever tip and slides off before the latch releases.

Run 14's cross-sections confirm the picture. At 12 mm inboard of the site the whole nominal lever cross-section is swept by the target hand, at 21 mm it is partly swept, and at 30-45 mm the target hand reaches about 3-6 mm lower at the top of the lever than the training hand ever does. So the lever is about 45 mm shorter and somewhat thinner, consistent with a uniform 0.7 scale. The natural repair is on the input side: make the first layer compute a "virtual handle site" moved along the lever toward the latch axis, so the learned placement lands on the real lever. Before designing it I need to know which inputs the policy actually uses to place the hand. I will first check that the predefined helpers survived the kernel restart, then measure by forward passes on training states how the actions change when I shift handle_pos, handle_to_eef_pos, door_pos, door_to_eef_pos and eef_pos (alone and in consistent combinations) by 2 cm along the lever, the door normal and vertical. A consistent whole-door shift is a real on-distribution change and serves as the reference response.

```python
for nm in ['NAMES', 'SHAPES', 'OBS_FIELDS', 'NORM', 'load', 'load_original', 'save_edit', 'drop_edit', 'edited', 'current_weights', 'normalize', 'policy_forward', 'policy_act']:
    print(nm, nm in globals())
W = {k: load_original(k) for k in NAMES}
print({k: v.shape for k, v in W.items()})
print('NORM keys', list(NORM.keys()) if hasattr(NORM, 'keys') else type(NORM))
mu = np.asarray(NORM['obs_mean']); var = np.asarray(NORM['obs_var']); eps_ = float(NORM['epsilon']); clip_obs = float(NORM['clip_obs'])
sig = np.sqrt(var + eps_)
print('clip_obs', clip_obs, 'eps', eps_)
names = []
for k, s in OBS_FIELDS.items():
    n = s.stop - s.start
    names += [f'{k}[{j}]' for j in range(n)] if n > 1 else [k]
print('\nidx name mean sigma | train obs min max (normalised)')
Xtr = (TR['obs'].reshape(-1, 64) - mu) / sig
for j in range(21):
    print(f'{j:2d} {names[j]:22s} mu {mu[j]:8.4f} sig {sig[j]:8.4f} | xnorm min {Xtr[:, j].min():7.2f} max {Xtr[:, j].max():7.2f}')
for j in range(49, 52):
    print(f'{j:2d} {names[j]:22s} mu {mu[j]:8.4f} sig {sig[j]:8.4f} | xnorm min {Xtr[:, j].min():7.2f} max {Xtr[:, j].max():7.2f}')
# check policy reproduces recorded actions
x, pre0, h0, pre1, h1, out = policy_forward(W, TR['obs'][:5].reshape(-1, 64))
print('max |policy_act - recorded| train:', np.abs(np.clip(out, -1, 1) - TR['actions'][:5].reshape(-1, 8)).max())
a_tg = policy_act(W, TG['obs'].reshape(-1, 64))
print('max |policy_act - recorded| target:', np.abs(a_tg - TG['actions'].reshape(-1, 8)).max())
```