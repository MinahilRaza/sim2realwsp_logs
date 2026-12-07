HYPOTHESIS: The target environment makes the arm about 0.71x as fast and delays every action by two control steps; the main damage is to the gripper logic: the policy keeps the gripper open while it reads fast joint motion and closes it gradually by rapid on/off switching as the hand descends, so the slower arm triggers closing early and the dead time turns the gradual closing into wide finger swings, giving closures while the hand is misaligned.

The kinematic checks give me the tools I need: hand position and orientation are reproduced from joint angles to 0.05 mm, and the carton-in-gripper-frame inputs follow the documented formula with the one-step lag (about 2 mm residual). Two steps ahead in the target, joint positions are predicted from the current velocity with residuals of 1-3 mrad (out of 6-8 mrad of motion), but velocities two steps ahead are poorly predictable for the oscillating joints, and the finger position is poorly predicted while it is flapping. An earlier result also matters here: the hand's high-frequency position jitter is no larger in the target than in training (about 1-2 mm), so the arm oscillation by itself is small in position and the gripper behaviour is the more likely cause of failure. I will now test how far the velocity-reading correction alone would go: on the recorded target episodes I evaluate the gripper command with joint velocity divided by 0.71 and the fingers set to open and at rest (what the policy would see if it had not flapped), find where along the approach the command first turns to "close", and compare the carton position in the gripper frame at that moment with where closing starts in training. If closing would then start at the training geometry, the velocity reading is the dominant fix; if it still starts early or late, more is needed.

```python
def first_sustained(mask, start=8, n=2):
    run = 0
    for t in range(start, len(mask)):
        run = run + 1 if mask[t] else 0
        if run >= n: return t - n + 1
    return -1

# TRAIN reference: first step where closing begins (finger drops below 0.038 after being open) and geometry there
ref = []
for e in range(100):
    gcol = obs_tr[e, :, 60]
    t0 = -1; opened = False
    for t in range(500):
        if gcol[t] > 0.039: opened = True
        if opened and gcol[t] < 0.0375: t0 = t; break
    if t0 > 0: ref.append(np.r_[t0, obs_tr[e, t0, M2E], obs_tr[e, t0, EP][2] - obs_tr[e, t0, MP][2]])
ref = np.array(ref)
print('TRAIN: closing begins (finger<0.0375): n', len(ref), ' median step', np.median(ref[:, 0]))
print('  carton in gripper frame at that step: median', np.round(np.median(ref[:, 1:4], 0), 3), ' 10-90%:', np.round(np.percentile(ref[:, 1:4], 10, 0), 3), np.round(np.percentile(ref[:, 1:4], 90, 0), 3))
print('  hand height above carton centre: median', np.round(np.median(ref[:, 4]), 3), np.round(np.percentile(ref[:, 4], [10, 90]), 3))

def cf_variant(obs, c_v=None, c_a=None, open_grip=False):
    o = obs.copy()
    if c_v: o[..., JV] = o[..., JV] / c_v
    if c_a: o[..., JA] = o[..., JA] / c_a
    if open_grip:
        o[..., 60] = 0.0395; o[..., 61] = -0.0395; o[..., 62] = 0; o[..., 63] = 0
    return policy_forward(W, o.reshape(-1, 64))[5].reshape(obs.shape[:-1] + (8,))

variants = dict(orig=dict(), orig_open=dict(open_grip=True), v71_open=dict(c_v=0.71, open_grip=True), v71_a50_open=dict(c_v=0.71, c_a=0.5, open_grip=True))
outs = {k: cf_variant(obs_tg, **kw) for k, kw in variants.items()}
print('\nTARGET episodes: first sustained (2 steps) close command along the recorded approach, and carton in gripper frame (x,y,z) there')
for k in variants:
    rows = []
    for e in range(20):
        t = first_sustained(outs[k][e, :, 7] > 0)
        rows.append(np.r_[t, obs_tg[e, min(t + 1, 499), M2E]])
    rows = np.array(rows)
    print(f'  {k:14s} median step {np.median(rows[:, 0]):5.0f}  median geometry {np.round(np.median(rows[:, 1:], 0), 3)}  | per-ep steps {rows[:, 0].astype(int)}')
print('   per-episode z in gripper frame at first close cmd (v71_open):', np.round([obs_tg[e, min(first_sustained(outs["v71_open"][e, :, 7] > 0) + 1, 499), M2E][2] for e in range(20)], 3))
# same detector on TRAIN recorded states with fingers forced open (to compare like with like)
out_tr_open = cf_variant(obs_tr, open_grip=True)
rows = np.array([np.r_[first_sustained(out_tr_open[e, :, 7] > 0), obs_tr[e, min(first_sustained(out_tr_open[e, :, 7] > 0) + 1, 499), M2E]] for e in range(100)])
print(f'  TRAIN orig_open: median step {np.median(rows[:, 0]):5.0f}  median geometry {np.round(np.median(rows[:, 1:], 0), 3)}  10-90% z {np.round(np.percentile(rows[:, 3], [10, 90]), 3)}')
```