HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the grip then arrives about 7 steps late and the release 12–16 steps late relative to the arm's schedule, which breaks the grasp and the placement.

The last run stopped on an indexing error: in one training episode my lift-onset detector fires after the reference release step, so the opening trace is shorter than the index. That is a bookkeeping issue in the evaluation code, not a finding. I will guard the index (use the last available step in that case) and rerun the same evaluation: the two reference lines (original weights with training and target gripper models) and the context offsets of the two candidate features. I expect the target-gripper line to show a grip delay of about +7 steps and a release delay of about +12 to +16 steps.

```python
def eval_train_replay(Wd, gm):
    rows = []
    for e, r0 in REF.items():
        r = replay_episode(Wd, O_tr, e, r0['wg'], r0['t_rel'], gm, r0['t_ct'] - 12)
        w = r['width']; tl = min(tl_tr[e], len(w) - 1)
        hold_lo = r['contact'] + 2; hold_hi = r0['t_rel'] - 25
        rows.append(dict(ep=e, x=O_tr[e, 0, 7], wg=r0['wg'] * 1000, grip_delay=(r['contact'] - r0['t_ct']) if r['contact'] > 0 else np.nan,
                         deficit_lift=(w[tl] - r0['wg']) * 1000, rel_delay=r['release'] if r['release'] is not None else np.nan,
                         early_narrow=(w[:max(r0['t_ct'] - 12, 1)].min() - r0['wg']) * 1000,
                         a7_hold_min=r['a7'][hold_lo:hold_hi].min() if r['contact'] > 0 and hold_hi > hold_lo else np.nan))
    return pd.DataFrame(rows)

r_tr0 = eval_train_replay(W, GM_R); r_tg0 = eval_train_replay(W, GM_T)
summarize(r_tr0, 'orig weights / TRAIN gripper')
summarize(r_tg0, 'orig weights / TARGET gripper')

U_APP = np.array([20, 179, 51]); U_REL = E_rel.copy(); SIG_REL = sig_rel.copy()
def make_edit(alpha=0.0, c_app=0.5, beta=0.0, c_rel=0.75, delta=0.0, base=None):
    Wd = {n: (base[n] if base is not None else load_original(n)).copy() for n in NAMES}
    Wd['W2'][7, U_APP] += alpha / len(U_APP)
    Wd['W2'][7, U_REL] -= beta * SIG_REL / len(U_REL)
    Wd['b2'][7] += alpha * c_app - beta * c_rel + delta
    return Wd
def ctx_offsets(Wd):
    return {k.split()[0]: round(float(M[k] @ (Wd['W2'][7] - W['W2'][7]) + Wd['b2'][7] - W['b2'][7]), 2) for k in keys}
print('\ncontext offsets of the gripper pre-activation (training means):')
print(' approach feature alone (alpha=1, c=0.5):', ctx_offsets(make_edit(alpha=1.0)))
print(' release feature alone  (beta=1, c=0.75):', ctx_offsets(make_edit(beta=1.0)))
print(' original mean a7 per context           :', {k.split()[0]: round(float(M[k] @ w7 + b7), 2) for k in keys})
print(' arm-output weights of the chosen units (rows 0-6 of W2), to show they are ordinary shared units:')
print('  approach units', U_APP, np.round(W['W2'][:7, U_APP], 2).tolist())
```