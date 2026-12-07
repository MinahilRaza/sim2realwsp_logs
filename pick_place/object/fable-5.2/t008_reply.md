HYPOTHESIS: The target carton is a scaled-down carton (top at about 0.924 m instead of 0.962 m, and narrower); the policy starts its first closing at a fixed absolute hand height/time learned for the tall carton (hand about 0.95 → 0.93 m), which is above the short carton's body, so the first grasp attempt misses or pinches the tip, and success depends on a fragile reopen-descend-reclose recovery.

Target seed 0 shows the recovery clearly: first close at step 73 (hand z 0.947, same as training), fingers meet nothing, the gripper reopens at steps 79-82, the hand continues down to 0.895 m, then closes again at step 85-88 and catches the carton with the centre 3.4 cm ahead of the grip site. So the policy has some closed-loop behaviour, but the first closing is not adapted to the carton height. I now want to know which inputs the closing decision and the descent actually read. I will take observations around the first-close moment in both environments and shift single inputs (carton z, relative z, hand z, finger positions) by physically meaningful amounts, and see how the gripper command and the arm actions respond; this identifies the input pathway to edit.

```python
W = {n: load_original(n) for n in NAMES}
std = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
print('obs_mean/std of key inputs:')
for nm, i in [('rel_x', 0), ('rel_y', 1), ('rel_z', 2), ('milk_x', 7), ('milk_y', 8), ('milk_z', 9), ('eef_x', 49), ('eef_y', 50), ('eef_z', 51), ('q0', 60), ('q1', 61)]:
    print(f'  {nm:7s} mean {NORM["obs_mean"][i]:.4f} std {std[i]:.4f}')
print('clip_obs', NORM['clip_obs'])
# verify forward reproduces recorded actions
out = policy_act(W, obs_tr[:5].reshape(-1, 64))
print('max abs diff policy_act vs recorded (train)', np.abs(np.clip(out, -1, 1) - np.clip(act_tr[:5].reshape(-1, 8), -1, 1)).max())
out = policy_act(W, obs_tg[:5].reshape(-1, 64))
print('max abs diff policy_act vs recorded (target)', np.abs(np.clip(out, -1, 1) - np.clip(act_tg[:5].reshape(-1, 8), -1, 1)).max())
print('recorded action range', act_tr.min(), act_tr.max())
def raw_out(W, obs):
    return policy_forward(W, obs)[5]
# sensitivity around first close: window offsets -6..+2 relative to first close, pre-contact
def collect(obs, fc, offs):
    X = []
    for e in range(obs.shape[0]):
        if fc[e] < 10: continue
        for o in offs:
            X.append(obs[e, fc[e] + o])
    return np.array(X)
for nm, obs_, fc_ in [('train', obs_tr, fc_tr), ('target', obs_tg, fc_tg)]:
    for offs in [(-6, -5, -4), (-2, -1, 0), (1, 2, 3)]:
        X = collect(obs_, fc_, offs)
        base = raw_out(W, X)
        print(nm, 'offsets', offs, 'base raw gripper out mean', base[:, 7].mean().round(3), 'frac>0', (base[:, 7] > 0).mean().round(2))
        for fname, idx, delta in [('rel_z', 2, 0.02), ('rel_z', 2, -0.02), ('milk_z', 9, 0.02), ('milk_z', 9, -0.02), ('eef_z', 51, 0.02), ('eef_z', 51, -0.02), ('q0', 60, -0.01), ('q1', 61, 0.01)]:
            X2 = X.copy(); X2[:, idx] += delta
            o2 = raw_out(W, X2)
            print(f'     {fname:7s} {delta:+.3f}: d(grip) {np.mean(o2[:, 7] - base[:, 7]):+.3f}  frac>0 {(o2[:, 7] > 0).mean():.2f} | d(arm raw) {np.mean(o2[:, :7] - base[:, :7], 0).round(2)}')
```