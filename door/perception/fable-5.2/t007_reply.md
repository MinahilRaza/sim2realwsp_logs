HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy aims 1 cm away from the real handle and fails to engage it in about a third of episodes.

Run 6 confirms the handle is physically where the training geometry puts it: target rewards match the model-predicted handle position to 0.00003 rms, but disagree with the observed handle position by 0.0093 rms. So this is a sensor fault, not a moved handle. No other position field is noisy; second differences match training for door_pos, eef_pos, joints and both door angles. Joint velocity and acceleration are rougher in the target (0.038 vs 0.020 and 1.06 vs 0.72), which I expect is the policy's own actions jittering in response to the noisy input rather than a separate change. I will now test that directly: check arm dynamics with a model of joint motion fitted on training, and run counterfactual forward passes on the recorded target observations with the bias removed, the noise removed, or both, to see how much each one changes the actions and in which task phase.

```python
W = {n: load_original(n) for n in NAMES}
# arm dynamics check: predict joint_vel[t+1] from (joint_vel[t], action[t,:7]) linear, fit on train, test on target
def dyn_xy(O, A):
    jv = fld(O, 'joint_vel'); X = np.concatenate([jv[:, :-1], A[:, :-1, :7], np.ones_like(jv[:, :-1, :1])], -1)
    return X.reshape(-1, 15).astype(np.float64), jv[:, 1:].reshape(-1, 7).astype(np.float64)
Xtr, Ytr = dyn_xy(O_tr[20:], tr['actions'][20:]); Xte, Yte = dyn_xy(O_tr[:20], tr['actions'][:20]); Xtg, Ytg = dyn_xy(O_tg, tg['actions'])
B, *_ = np.linalg.lstsq(Xtr, Ytr, rcond=None)
print('arm dynamics linear model (data model, fitted on train eps 20-99): rms resid per joint')
print('  held-out train eps 0-19:', np.sqrt(((Xte @ B - Yte) ** 2).mean(0)))
print('  target eps 0-19        :', np.sqrt(((Xtg @ B - Ytg) ** 2).mean(0)))
# early free-space steps only (t<15), where states are nearly identical
def dyn_early(O, A, T=15):
    jv = fld(O, 'joint_vel'); X = np.concatenate([jv[:, :T], A[:, :T, :7], np.ones_like(jv[:, :T, :1])], -1)
    return X.reshape(-1, 15).astype(np.float64), jv[:, 1:T + 1].reshape(-1, 7).astype(np.float64)
Xa, Ya = dyn_early(O_tr[20:], tr['actions'][20:]); Be, *_ = np.linalg.lstsq(Xa, Ya, rcond=None)
Xb, Yb = dyn_early(O_tr[:20], tr['actions'][:20]); Xc, Yc = dyn_early(O_tg, tg['actions'])
print('  early steps, held-out train:', np.sqrt(((Xb @ Be - Yb) ** 2).mean(0)))
print('  early steps, target        :', np.sqrt(((Xc @ Be - Yc) ** 2).mean(0)))

# recorded actions == policy on recorded obs?
a_rec = policy_act(W, O_tg.reshape(-1, 64)).reshape(20, 500, 8)
print('\nmax |policy(obs) - recorded action| target:', np.abs(a_rec - tg['actions']).max(), ' train:', np.abs(policy_act(W, O_tr.reshape(-1, 64)).reshape(100, 500, 8) - tr['actions']).max())

# counterfactual observations
def with_handle(O, handle):
    O2 = O.copy(); O2[..., F['handle_pos']] = handle; O2[..., F['handle_to_eef_pos']] = handle - O[..., F['eef_pos']]; return O2
bias = np.array([0.01, 0.0, 0.0])
O_clean = with_handle(O_tg, pred_tg)                       # bias and noise removed
O_nobias = with_handle(O_tg, hpT - bias)                   # bias removed, noise kept
O_nonoise = with_handle(O_tg, pred_tg + bias)              # noise removed, bias kept
acts = {k: policy_act(W, v.reshape(-1, 64)).reshape(20, 500, 8) for k, v in dict(rec=O_tg, clean=O_clean, nobias=O_nobias, nonoise=O_nonoise).items()}
print('\nrms action difference vs fully clean observation, per action dim:')
for k in ('rec', 'nobias', 'nonoise'):
    print(f'  {k:8s}', np.sqrt(((acts[k] - acts['clean']) ** 2).mean((0, 1))))
print('mean (signed) action difference recorded-biased-no-noise minus clean:', (acts['nonoise'] - acts['clean']).mean((0, 1)))
```