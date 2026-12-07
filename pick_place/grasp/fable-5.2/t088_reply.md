HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The clearance check passes for the target case. The grip site passes the carton top a median 17 steps before reversal; with the approach offset +0.7 and the slow gripper the opening there is 70 mm (margin over the grasp opening median 24.7 mm, p10 13.7 mm, 4% below 8 mm), close to the training reference of 74 mm (p10 margin 16.6 mm, 1% below 8 mm). With the fast gripper the same edit pre-closes too far (19% below 8 mm), so I expect some loss in the training environment, which is reported but not required. Adding the progress-gated kappa raised the opening at crossing to 73.6 mm, which means the carry-progress units are not fully in their early state during the approach and partly cancel the offset. I now measure the two gating signals directly along the episode (approach, around reversal, relative to the open command, after release), per episode, to see how clean each gate is and whether in some episodes the net approach offset becomes too small or negative.

```python
def gate_signals(dd):
    obs = dd['obs']; E = obs.shape[0]
    H = np.zeros((E, 500, 256), dtype=np.float32)
    for e in range(E):
        H[e] = policy_forward(W0d, obs[e])[4]
    a_sig = (H[:, :, A_units]*np.array(sA)).mean(-1)     # +1 approach, -1 after reversal
    c_sig = (H[:, :, C_units]*np.array(sC)).mean(-1)     # -1 early, +1 late carry
    return H, a_sig, c_sig
H_tr, a_tr, c_tr = gate_signals(D['tr'])
H_tg, a_tg, c_tg = gate_signals(D['tg'])
print('sA', sA, 'sC', sC)
def q3(x): return '%.2f [%.2f, %.2f]' % (np.median(x), np.quantile(x, .1), np.quantile(x, .9))
print('TRAIN states, relative to reversal (valid eps n=%d): step: A-signal median [p10,p90] | C-signal median [p10,p90] | max C' % len(eps_v))
for k in [40, 30, 20, 15, 10, 5, 2, 0, -3, -6, -10, -15]:
    a_ = np.array([a_tr[e, max(trev_v[i]-k, 0)] for i, e in enumerate(eps_v)]); c_ = np.array([c_tr[e, max(trev_v[i]-k, 0)] for i, e in enumerate(eps_v)])
    print('  k=%4d  A %s | C %s | max C %.2f' % (k, q3(a_), q3(c_), c_.max()))
print('TRAIN states, relative to open command (n=%d)' % len(Rt))
for k in [-40, -30, -20, -15, -12, -9, -6, -3, 0, 3, 7, 12, 20, 40, 100]:
    a_, c_ = [], []
    for _, r in Rt.iterrows():
        e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); t = min(int(r.t_open) + k, 499)
        if k < 0 and t < ls_all[(True, int(r.seed))] + 3: continue
        a_.append(a_tr[e, t]); c_.append(c_tr[e, t])
    print('  t_open%+4d (n=%d)  A %s | C %s' % (k, len(a_), q3(np.array(a_)), q3(np.array(c_))))
print('TARGET states, relative to open command (n=%d)' % len(Rg))
for k in [-30, -20, -12, -6, 0, 6, 12, 20, 40, 100]:
    a_, c_ = [], []
    for _, r in Rg.iterrows():
        e = int(np.where(D['tg']['seed'] == r.seed)[0][0]); t = min(int(r.t_open) + k, 499)
        a_.append(a_tg[e, t]); c_.append(c_tg[e, t])
    print('  t_open%+4d  A %s | C %s' % (k, q3(np.array(a_)), q3(np.array(c_))))
```