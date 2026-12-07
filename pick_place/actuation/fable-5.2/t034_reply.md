HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The edit is saved (W0 columns 35-41 and all 256 entries of b0 changed, largest bias change 0.11; all other tensors untouched) and reproduces the checked counterfactual to 4e-7; a copy is in /work/best_1 and the notes are written. Two things remain to verify about it. First, that the rescaled reading keeps the network's inputs inside the range it was trained on: I will compare the distribution of the normalised joint-velocity inputs as the edited network effectively sees them in the target with the training distribution, and the saturation of first-layer units. Second, that the "same motion at 0.71 of the speed" relation holds at other task events than the release, namely at the first grasp and at the lift, by comparing joint velocities there between environments. If the effective inputs stay in range and the velocity ratio is about 0.71 at these events too, the edit presents training-equivalent states throughout the task and not only in the approach.

```python
xt = normalize(obs_tr.reshape(-1, 64)); xg = normalize(obs_tg.reshape(-1, 64)); xgX = normalize(Xread(obs_tg.reshape(-1, 64), 0.71))
print('normalised joint velocity inputs: percentiles of |x| per joint (50, 95, 99, max)')
for nm, xx in (('training (as seen)', xt), ('target unchanged', xg), ('target as read by edit', xgX)):
    p = np.percentile(np.abs(xx[:, JV]), [50, 95, 99, 100], axis=0)
    print(f'  {nm:24s} p50 {np.round(p[0], 2)} p95 {np.round(p[1], 2)} p99 {np.round(p[2], 2)} max {np.round(p[3], 2)}')
# first-layer saturation
h0_tr = policy_forward(W_orig, obs_tr.reshape(-1, 64))[2]; h0_tg = policy_forward(W_orig, obs_tg.reshape(-1, 64))[2]; h0_x = policy_forward(Wc, obs_tg.reshape(-1, 64))[2]
print('share of first-layer activations with |h0| > 0.98: training', (np.abs(h0_tr) > 0.98).mean().round(4), ' target original', (np.abs(h0_tg) > 0.98).mean().round(4), ' target edited', (np.abs(h0_x) > 0.98).mean().round(4))
h1_tr = policy_forward(W_orig, obs_tr.reshape(-1, 64))[4]; h1_tg = policy_forward(W_orig, obs_tg.reshape(-1, 64))[4]; h1_x = policy_forward(Wc, obs_tg.reshape(-1, 64))[4]
print('share of second-layer activations with |h1| > 0.98: training', (np.abs(h1_tr) > 0.98).mean().round(4), ' target original', (np.abs(h1_tg) > 0.98).mean().round(4), ' target edited', (np.abs(h1_x) > 0.98).mean().round(4))

# velocity ratio at task events: first grasp, lift onset (+3 steps), mid-carry (carton y crossing 0)
def vel_at(obs, phases, pfs, kind):
    out = {}
    for e in range(obs.shape[0]):
        if kind == 'grasp':
            t = pfs[e, 1]
        elif kind == 'lift':
            t = pfs[e, 2]
        elif kind == 'carry_y0':
            l = pfs[e, 2]
            if l < 0: continue
            idx = np.nonzero((obs[e, l:, MP][:, 1] > 0.0) & phases[e, l:, 1])[0]
            t = l + idx[0] if len(idx) else -1
        elif kind == 'approach_mid':
            g = pfs[e, 1]; t = g // 2 if g > 20 else -1
        if t is None or t < 0: continue
        out[e] = obs[e, t, JV]
    return out
for kind in ('approach_mid', 'grasp', 'lift', 'carry_y0'):
    vt_ = vel_at(obs_tr, tr['phases'], tr['phase_first_step'], kind); vg_ = vel_at(obs_tg, tg['phases'], tg['phase_first_step'], kind)
    Vt = np.array(list(vt_.values())); Vg = np.array(list(vg_.values()))
    sp_t = np.linalg.norm(Vt, axis=1); sp_g = np.linalg.norm(Vg, axis=1)
    print(f'{kind:13s}: training n={len(Vt)} median joint-speed norm {np.median(sp_t):.3f} | target n={len(Vg)} median {np.median(sp_g):.3f} | ratio {np.median(sp_g)/np.median(sp_t):.2f}')
    print(f'      median velocities training {np.round(np.median(Vt, 0), 3)}')
    print(f'      median velocities target   {np.round(np.median(Vg, 0), 3)}  target/0.71 {np.round(np.median(Vg, 0) / 0.71, 3)}')
```