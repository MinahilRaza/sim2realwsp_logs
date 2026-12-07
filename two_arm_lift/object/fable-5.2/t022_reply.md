HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends at a fixed, saturated shoulder rate timed for the training handle height, so its open fingers reach bar-top height about 10 steps too early, while the gripper is still about 5 cm inside the handle bar instead of 1.7 cm, land on the rim or a bar and stay pressed there; the absolute gripper-closing and hold heights additionally leave too little lift clearance.

The training statistics show how the approach is organised: the shoulder joint is saturated at +1 in 95-100% of approach steps and alone produces the descent (about -23 mm of intended vertical offset), so the descent rate is nearly fixed (2.1-2.7 mm per step), whereas the horizontal closing rate adapts strongly to the distance to cover (0.5 mm per step for near handles, 3.5 for far ones, correlation 0.8-0.9). So the horizontal alignment is feedback-controlled but scheduled against a descent time of about 25 steps, and the target cuts that time to about 15 steps. This suggests the needed change is a slower descent during the approach (roughly half speed, since the height to lose is 3.3 cm instead of 6.1 cm and the horizontal distance is slightly larger). I will test that physical requirement as a counterfactual with the predictor before looking for where to implement it: scale only the shoulder command of both arms by a few factors, with and without the vertical coordinate change, and see whether the predicted touchdown clearance on the 100 target starts reaches the training level. I will also print the pre-clip shoulder outputs, since a saturated output cannot be slowed by a small gain change.

```python
def preclip(W, obs):
    return policy_forward(W, obs.reshape(-1, 119))[5].reshape(obs.shape[:-1] + (16,))

# pre-clip shoulder outputs by phase (train recorded)
pc_tr = preclip(W_orig, obs_tr)
for r in (0, 1):
    j = 8*r + 1
    print(f'robot{r} shoulder pre-clip output: approach t=3..18 pct 5/25/50/75/95: {np.percentile(pc_tr[:, 3:19, j], [5, 25, 50, 75, 95]).round(2)}; t=25..45: {np.percentile(pc_tr[:, 25:46, j], [5, 25, 50, 75, 95]).round(2)}; lift t=50..90: {np.percentile(pc_tr[:, 50:91, j], [5, 25, 50, 75, 95]).round(2)}; hold t=300..499: {np.percentile(pc_tr[:, 300:, j], [5, 25, 50, 75, 95]).round(2)}')
print('pre-clip all outputs, approach t=3..18 median:', np.median(pc_tr[:, 3:19].reshape(-1, 16), 0).round(2))
print('pre-clip all outputs, hold t=300.. median   :', np.median(pc_tr[:, 300:].reshape(-1, 16), 0).round(2))

def path_summary(name, P, ts=(0, 5, 10, 15, 20, 25, 30)):
    for r in (0, 1):
        _, eloc = tips_local(P, r)
        print(f'  {name} r{r} median eef (radial y, z) mm in pot frame at t={ts}: ' + ' '.join(f'({np.median(eloc[:, t, 1])*1000:.0f},{np.median(eloc[:, t, 2])*1000:.0f})' for t in ts))
path_summary('train rec          ', obs_tr[:, :46]); path_summary('target orig (pred) ', P_b); path_summary('target virtual     ', P_c)

def scaled_shoulder(fn, k):
    def f(o):
        a = np.clip(fn(o), -1, 1).copy(); a[:, 1] *= k; a[:, 9] *= k; return a
    return f
print('\ncounterfactual: shoulder command scaled after clipping (both arms), TARGET starts, b=0.084')
RES_S = {}
for k in (0.75, 0.5, 0.35):
    P_s, _ = free_rollout(scaled_shoulder(orig_fn, k), init_T, 70); RES_S[('orig', k)] = td_summary(f'orig x{k}', P_s, 0.084)
    P_s2, _ = free_rollout(scaled_shoulder(virt_fn, k), init_T, 70); RES_S[('virt', k)] = td_summary(f'virt x{k}', P_s2, 0.084)
```