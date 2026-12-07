HYPOTHESIS: the target cube is ~17-20% larger; the finger spacing while holding it is correspondingly wider (4.9-7.0 cm vs 4.1-6.0 cm), which the network reads as "not yet grasped" and suppresses its lift command, so the heavier cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent barely corrects lateral error along the finger axis.

Both lateral diagnostics are in: the residual finger-axis offset at grasp onset is mostly uncorrected initial error (corr 0.79 with the initial y offset, y tracking gain ≈0.001 vs 0.009 in x), and scaling the gripper_to_cube x/y inputs by 1.5-2 increases the y correction strongly while changing hover and onset actions only mildly. I will now build the primary candidate edit for the hover problem: a remap of the gripper_qpos (and qvel) input columns of W0 so that the perceived finger opening is scaled by the inverse cube-size ratio (≈0.855, so a target hold width maps onto the corresponding training hold width for any yaw) — variant (i) pure scaling, variant (ii) affine about the fully-open point — folded into W0 columns 56-59 and b0. The offline check: on approach states (gripper fully open) the actions should be almost unchanged (so the approach is untouched), on target hover states the lift command should rise toward the training-like level (~0.0008), and on training hover states it should change little; the edit is implemented via a helper that returns modified tensors, which I then evaluate with policy_forward before saving.

```python
W0o, b0o = load_original('W0'), load_original('b0')
def remap_qpos(s, keep_open=False):
    """Perceived finger pos q' = s*q + c (c=0 pure scaling; keep_open: fixed point at the open limit +-0.04).
    Fold into W0 columns 56..59 (qpos, qvel) and b0, acting on normalised inputs."""
    W0n, b0n = load('W0').copy(), load('b0').copy()
    # start from original columns to make it idempotent
    W0n[:,56:60] = W0o[:,56:60]
    b0n = b0n - (W0n[:,56:60] @ np.zeros(4))  # placeholder
    b_shift = np.zeros(256)
    for j, lim in [(56, 0.04), (57, -0.04)]:
        c = 0.0 if not keep_open else (1-s)*lim
        # x' = (s q + c - mu)/sd = s x + (s mu + c - mu)/sd
        x_shift = (s*mu[j] + c - mu[j])/sd[j]
        b_shift += W0o[:,j]*x_shift
        W0n[:,j] = W0o[:,j]*s
    for j in [58,59]:  # qvel scales with s, mean ~0
        x_shift = (s*mu[j]-mu[j])/sd[j]; b_shift += W0o[:,j]*x_shift; W0n[:,j] = W0o[:,j]*s
    b0n = load_original('b0') + (load('b0')-load_original('b0')) + b_shift   # keep other b0 edits (none yet)
    return W0n, b0n
def with_edit(W0n,b0n):
    W2 = dict(W); W2['W0']=W0n; W2['b0']=b0n; return W2
def act_w(Wd, O): return policy_act(Wd, O)
# evaluation sets
appr_tr = otr[:, 20:70, :].reshape(-1,60); appr_tg = otg[:,20:70,:].reshape(-1,60)
sets = {'train approach':appr_tr, 'target approach':appr_tg, 'onset':onset_o, 'train hover':O_hover_tr, 'target hover':O_hover_tg}
base = {n: act(O) for n,O in sets.items()}
for s, keep in [(0.855,False),(0.855,True),(0.80,False),(1/1.258,True)]:
    W0n,b0n = remap_qpos(s, keep); Wd = with_edit(W0n,b0n)
    print('--- s=%.3f keep_open=%s ---'%(s,keep))
    for n,O in sets.items():
        A2 = act_w(Wd,O); A1 = base[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f  a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), A1[:,7].mean(), A2[:,7].mean()))
```