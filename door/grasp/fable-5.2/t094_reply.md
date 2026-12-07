HYPOTHESIS: The target gripper is weak (fingers stall under contact load and cannot hold against the handle), so finger 0 cannot open against handle contact while the policy keeps pushing (eps 5, 14), and in the hold the handle pushes finger 0 to its limit while finger 1 closes on nothing, which the policy reads as a closed gripper and answers with a weak pull (ep 1).

Run 93 gives the ep1 time course. The door reaches 0.303 rad at step 260 with finger 0 at its 0.040 limit, finger 1 at zero and the handle 35 mm off-centre in the gripper. The original command then decays from 79 to 59 mrad/step, the handle relaxes from 1.57 to 1.46 rad, and the door sags to 0.271. The training twin of the same initial state holds 110 falling to 85 and ends at 0.377. Q3 commands 119 falling to 102 on the same ep1 states, above the training twin throughout, so I expect ep1-type episodes to stay open.

The edit is saved and the diagnosis is complete; what remains is to show the gates are not tuned to a few cases. This run measures the margins of the detectors. It reports the finger-0 speed distribution in lagging states (it should be clearly bimodal around the 0.03 m/s veto), the lag distribution in healthy states against the 3.5 mm threshold, and how the relay counts would change if either threshold were moved by ±30%. It also decomposes the bias changes so that I can describe the edit exactly. The gates are robust if the counts in successes and jams barely move across those threshold changes.

```python
import numpy as np
A, B, V, C = 61, 191, 215, 164
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
# 1. finger-0 speed in lagging, non-pinned entry states (the population the veto must split)
for nm, obs, succ in [('target', otg, tg['success']), ('train', otr, tr['success'])]:
    lag = -(obs[:, :, 60] + obs[:, :, 61]); hqv = obs[:, :, 13]; hgv = obs[:, :, 6]
    thrA = 0.0035 + 0.00625 * hqv + 0.0375 * hgv
    pinned = (-obs[:, :, 61] - 3 * obs[:, :, 60]) > (0.004 + 0.005 * hqv + 0.030 * hgv)
    m = (lag > thrA) & ~pinned
    v = obs[:, :, 62][m]
    hist = np.histogram(v, bins=[-1, -0.005, 0.005, 0.01, 0.02, 0.03, 0.04, 0.046, 1])[0]
    print('%s lagging non-pinned states n %d: finger-0 speed histogram (<-0.005, 0-0.005, 0.005-0.01, 0.01-0.02, 0.02-0.03, 0.03-0.04, 0.04-0.046, >0.046): %s' % (nm, m.sum(), hist))
    s = succ.astype(bool)[:, None] & np.ones_like(m)
    for vt in [0.02, 0.03, 0.04]:
        for lt in [0.0025, 0.0035, 0.0045]:
            mm = (lag > lt + 0.00625 * hqv + 0.0375 * hgv) & ~pinned & (obs[:, :, 62] < vt)
            print('    veto %.2f m/s, lag threshold %.1f mm: relief states in successes %3d (episodes %2d, longest share of one episode %3d) | in failures %3d'
                  % (vt, lt * 1000, (mm & s).sum(), (mm & s).any(1).sum(), (mm & s).sum(1).max(), (mm & ~s).sum()))
    # healthy margin: lag distribution in successful episodes before the handle is turned, outside relief states
    h = s & (np.abs(hqv) < 0.15) & (hgv < 0.02)
    print('  %s successes, entry phase: lag q50 %.2f q90 %.2f q99 %.2f mm ; share above 3.5 mm %.3f' % (nm, *(np.quantile(lag[h], [0.5, 0.9, 0.99]) * 1000), (lag[h] > 0.0035).mean()))

# 2. exact description of the bias changes
h0_o_tr = policy_forward(orig, otr.reshape(-1, 64))[2]; h1_o_tr = policy_forward(orig, otr.reshape(-1, 64))[4]
db1 = WQ3['b1'] - orig['b1']; db1[C] = 0
cand = sum(orig['W1'][:, u] * h0_o_tr[:, u].mean() for u in [A, B, V]) + WQ3['W1'][:, B]
cand[C] = 0
print('\nb1 change = mean contribution of the three replaced units (training data) + B injection column (cancels its off state)? max abs residual %.4f (max |db1| %.3f)' % (np.abs(db1 - cand).max(), np.abs(db1).max()))
db2 = WQ3['b2'] - orig['b2']
cand2 = WQ3['W2'][:, C] + orig['W2'][:, C] * h1_o_tr[:, C].mean()
print('b2 change = relief column (cancels relay off state) + mean contribution of the replaced layer-1 unit? max abs residual %.4f' % np.abs(db2 - cand2).max())
print('relief column / ux =', np.round(WQ3['W2'][:7, C] / ux, 4), ' ; relay on adds 2 x column: joints %.2f x ux, a7 %.2f' % (2 * (WQ3['W2'][:7, C] / ux).mean(), 2 * WQ3['W2'][7, C]))
print('importance of replaced units (|outgoing weight| x activation std, rank among 256): layer 0:',
      [(u, int((np.linalg.norm(orig['W1'], axis=0) * h0_o_tr.std(0)).argsort().argsort()[u])) for u in [A, B, V]],
      ' layer 1:', (C, int((np.linalg.norm(orig['W2'], axis=0) * h1_o_tr.std(0)).argsort().argsort()[C])))
# 3. B injection: is it the hidden shift between reading the fingers the original way and the re-read way, in pinned states?
h0q_tg = out['target'][0]
pin = (h0q_tg[:, :, B] > 0.5).reshape(-1)
obs_pin = otg.reshape(-1, 64)[pin]
h0_orig_pin = policy_forward(orig, obs_pin)[2]; h0_rr_pin = policy_forward(WR, obs_pin)[2]
keep = np.setdiff1d(np.arange(256), [A, B, V])
shift = (orig['W1'][:, keep] @ (h0_orig_pin[:, keep] - h0_rr_pin[:, keep]).T).mean(1)
inj = 2 * WQ3['W1'][:, B]; inj[C] = 0; shift[C] = 0
print('B injection (2 x column) vs mean layer-1 input shift original-minus-reread in pinned target states: cosine %.3f, norm ratio %.2f' % (inj @ shift / np.linalg.norm(inj) / np.linalg.norm(shift), np.linalg.norm(inj) / np.linalg.norm(shift)))
```