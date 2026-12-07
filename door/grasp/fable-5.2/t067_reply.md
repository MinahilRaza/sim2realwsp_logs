HYPOTHESIS: The policy relies on finger force to finish opening while its fingertip is already touching the handle; the target gripper is too weak for that, so finger 0 stalls under the arm's forward push while the policy, reading finger 1 as open, keeps pushing, and later it under-commands the pull because the hold reading looks like an empty gripper.

The matched episodes correct an earlier belief of mine. Up to the moment of contact the fingers open at the same rate in both environments (episode 14: 0.0146 vs 0.0124 at step 40, 0.0281 vs 0.0283 at step 48), because the policy itself opens gradually at 1.5-2 mm/step, below the target's 2.5 mm/step cap. The difference appears at contact: in training the finger keeps opening against the handle while the arm advances (ep14: 0.031, 0.033, 0.034, 0.035), and in the target it stops dead at 0.030. So the cause is finger force, not opening speed, and the physically matched compensation is for the arm to stop pushing forward while finger 0 is behind, without the sideways and along-handle sweep that comes with the network's closed-gripper reaction. That reaction cannot be separated into a pure depth component through the inputs, so the remaining way is a small gated correction at the output: when finger 0 lags and is not fully closed, add a joint-space term that cancels the forward push only. This is the fallback kind of edit, and I will say so. Before building it, I emulate it on recorded states: the re-read-only policy plus a depth-only relief of about 33 mm/step, gated by the existing lag detector and vetoed when finger 0 is below about 1 cm (the pinned case, left to baseline behaviour). I check the net command per jam episode and rerun the rough free-space extrapolation. The emulation should show depth command near zero with sideways and along-handle commands unchanged, and the gripper returning inside the entry window.

```python
ux = Jp[0].copy()                       # joint change (rad) per metre of pure depth retreat in the gripper frame
print('depth-only joint direction (rad per m):', ux.round(2), '| check ux@J =', (ux @ J).round(3))
DX = 0.033                               # commanded relief (m/step) ~ the size of the forward push in the jam states
dA_arm = DX * ux / 0.05
print('relief action delta (arm joints):', dA_arm.round(2), ' -> commanded displacement', local_disp(np.concatenate([dA_arm, [0]])[None])[0].round(1))
DA = np.concatenate([dA_arm, [-0.6]])
def gB_of(S, thr=0.010, w=0.002):
    return 0.5 * (1 + np.tanh((thr - S[:, 60]) / w))
def emu_Q(S, Wbase=None, with_veto=True):
    Wbase = WRE_ if Wbase is None else Wbase
    pre_out = policy_forward(Wbase, S)[5]
    gA = gate_val(Wnew, S)                       # same lag detector unit as saved (unit 61 row unchanged)
    gB = gB_of(S) if with_veto else np.zeros(len(S))
    gC = 0.5 * (1 + np.tanh(3.0 * (2 * (gA - gB) - 1)))
    return np.clip(pre_out + gC[:, None] * DA[None, :], -1, 1), gC
print('\nlag states per episode: commanded [x y z] mm/step and a7: original | reread-only | emulated relief (with veto) | relief gate mean | f0 mean')
for nm_, O, det_, eps_ in [('tg', Otg, det_tg, [5, 14, 6, 16, 18, 19, 7, 9]), ('tr', Otr, det_tr, [11, 53, 9, 56, 7, 47])]:
    for e in eps_:
        S = O[e][det_[e] > 0.5]
        if len(S) == 0: continue
        ao = a_out(WORIG_, S); ar = a_out(WRE_, S); aq, gC = emu_Q(S)
        print('  %s%-3d n=%3d | %s %+.2f | %s %+.2f | %s %+.2f | gate %.2f | f0 %.3f' % (nm_, e, len(S), local_disp(ao).mean(0).round(0), ao[:, 7].mean(), local_disp(ar).mean(0).round(0), ar[:, 7].mean(), local_disp(aq).mean(0).round(0), aq[:, 7].mean(), gC.mean(), S[:, 60].mean()))
# frac of relief-gate activity over all states, by phase
for nm_, O in [('TRAIN', Otr), ('TARGET', Otg)]:
    S = O.reshape(-1, 64); aq, gC = emu_Q(S); gC = gC.reshape(O.shape[0], 500)
    pm = phase_masks(O)
    print(nm_, 'relief gate > 0.5 fraction by phase:', {k: round(float((gC[m] > 0.5).mean()), 4) for k, m in pm.items()}, '| episodes with any gate>0.5:', np.where((gC > 0.5).any(1))[0].tolist())
```