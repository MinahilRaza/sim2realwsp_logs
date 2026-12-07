HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

With the release gate restricted to units 2 and 76 the approach offset is intact (+0.69 to +0.70 on both state sets) and there is no increase of open commands after reversal (2%) or of close commands after release. Kappa 2.0 advances the open command by a median 9 steps (p10 5, p90 13 on training states; 5-18 on target states), so essentially never beyond the 13-step lag difference. Kappa 2.5-3.0 would release earlier than the training release point in 25-50% of episodes, where the slack is only about 5 steps. So kappa 2.0 is the conservative choice: it moves the predicted release from x about -0.05 back to about the compartment centre. Next is the most direct offline check of the grasp fix, on the recorded target episodes themselves, one row per episode: the recorded opening at the arm reversal, the replayed opening for the original policy (which validates the replay), the replayed opening for the edited policy, and the grasp opening from the matched training episode. The edit should bring the eight failed-grasp episodes to within a few millimetres of the grasp opening without making the already successful ones close much earlier.

```python
We_ = build(0.7, 2.0)
rows = []
tgD, trD = D['tg'], D['tr']
gi = list(tgD['phase_names']).index('grasp') if 'phase_names' in tgD else 1
for e, s_ in enumerate(tgD['seed']):
    s_ = int(s_); trv = ls_all.get((False, s_), None)
    if trv is None: rows.append(dict(seed=s_)); continue
    trv = int(trv)
    etr = int(np.where(trD['seed'] == s_)[0][0]); tg_tr = int(trD['phase_first_step'][etr, 1]); trv_tr = ls_all.get((True, s_), None)
    gw_ = trD['width'][etr, tg_tr+2] if tg_tr >= 0 else np.nan
    T_ = trv + 8
    Wo_, Ao_, _ = replay(W0d, tgD, [e], T_); Wn_, An_, _ = replay(We_, tgD, [e], T_)
    def lead(A):   # steps before reversal of the start of the last unbroken run of close commands
        t = trv
        while t > 0 and A[0, t-1] > 0: t -= 1
        return trv - t
    rows.append(dict(seed=s_, succ=int(tgD['success'][e]), grasp_step=int(tgD['phase_first_step'][e, 1]), trev=trv, trev_train=trv_tr, w_rec=tgD['width'][e, trv], w_replay_orig=Wo_[0, trv], w_replay_edit=Wn_[0, trv],
                     grasp_w_train=gw_, gap_rec=tgD['width'][e, trv]-gw_, gap_edit=Wn_[0, trv]-gw_, gap_edit_p5=Wn_[0, trv+5]-gw_, lead_orig=lead(Ao_), lead_edit=lead(An_),
                     w_edit_k15=Wn_[0, max(trv-15, 0)], w_rec_k15=tgD['width'][e, max(trv-15, 0)]))
tab = pd.DataFrame(rows)
print(tab.round(1).to_string())
ok = tab.dropna(subset=['grasp_w_train'])
print('replay check (original policy, target states): mean |replayed - recorded opening at reversal| = %.1f mm, bias %.1f mm' % (np.abs(ok.w_replay_orig-ok.w_rec).mean(), (ok.w_replay_orig-ok.w_rec).mean()))
print('gap to grasp opening at reversal: recorded median %.1f mm, edited median %.1f mm; edited within 5 mm: %d of %d, within 10 mm: %d of %d' % (ok.gap_rec.median(), ok.gap_edit.median(), (ok.gap_edit <= 5).sum(), len(ok), (ok.gap_edit <= 10).sum(), len(ok)))
```