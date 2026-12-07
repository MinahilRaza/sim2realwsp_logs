HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The last run failed only because my working dictionary D does not hold the phase_first_step array under that key, so no result yet. I will read the phase arrays straight from the .npz files and rerun the same per-episode check on the 20 recorded target episodes. The check is unchanged: the replay of the original policy should reproduce the recorded opening at reversal within a few millimetres, and the edited policy should bring the failed-grasp episodes close to the grasp opening measured in the matched training episode.

```python
print(sorted(D['tr'].keys()))
ztr = np.load('/data/train_rollouts.npz', allow_pickle=True); ztg = np.load('/data/target_rollouts.npz', allow_pickle=True)
pfs_tr, pfs_tg = ztr['phase_first_step'], ztg['phase_first_step']; succ_tg = ztg['success']
We_ = build(0.7, 2.0)
rows = []
tgD, trD = D['tg'], D['tr']
for e, s_ in enumerate(tgD['seed']):
    s_ = int(s_); trv = ls_all.get((False, s_), None)
    if trv is None: rows.append(dict(seed=s_)); continue
    trv = int(trv)
    etr = int(np.where(trD['seed'] == s_)[0][0]); tg_tr = int(pfs_tr[etr, 1]); trv_tr = ls_all.get((True, s_), None)
    gw_ = trD['width'][etr, tg_tr+2] if tg_tr >= 0 else np.nan
    T_ = trv + 8
    Wo_, Ao_, _ = replay(W0d, tgD, [e], T_); Wn_, An_, _ = replay(We_, tgD, [e], T_)
    def lead(A):
        t = trv
        while t > 0 and A[0, t-1] > 0: t -= 1
        return trv - t
    rows.append(dict(seed=s_, succ=int(succ_tg[e]), grasp_step=int(pfs_tg[e, 1]), trev=trv, trev_train=trv_tr, w_rec=tgD['width'][e, trv], w_replay_orig=Wo_[0, trv], w_replay_edit=Wn_[0, trv],
                     grasp_w_train=gw_, gap_rec=tgD['width'][e, trv]-gw_, gap_edit=Wn_[0, trv]-gw_, gap_edit_p5=Wn_[0, trv+5]-gw_, lead_orig=lead(Ao_), lead_edit=lead(An_),
                     w_edit_k15=Wn_[0, max(trv-15, 0)], w_rec_k15=tgD['width'][e, max(trv-15, 0)]))
tab = pd.DataFrame(rows)
print(tab.round(1).to_string())
ok = tab.dropna(subset=['grasp_w_train'])
print('replay check (original policy, target states): mean |replayed - recorded opening at reversal| = %.1f mm, bias %.1f mm' % (np.abs(ok.w_replay_orig-ok.w_rec).mean(), (ok.w_replay_orig-ok.w_rec).mean()))
print('gap to grasp opening at reversal: recorded median %.1f mm, edited median %.1f mm; edited within 5 mm: %d of %d, within 10 mm: %d of %d' % (ok.gap_rec.median(), ok.gap_edit.median(), (ok.gap_edit <= 5).sum(), len(ok), (ok.gap_edit <= 10).sum(), len(ok)))
```