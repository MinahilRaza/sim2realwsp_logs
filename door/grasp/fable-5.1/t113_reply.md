HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

The edit is saved (W2 only, other tensors untouched) and copied to /work/best_1. Now I check robustness episode by episode rather than on pooled statistics: for each of the 120 recorded episodes, the fraction of opening-window steps with a decisive open command before/after, the open-command fraction during the first 25 steps (should stay low), and the sign agreement with the original during turning; a robust fix should raise decisiveness in essentially every episode without introducing far-phase opening in any. I also verify the premise on target data excluding the two jammed episodes: when the original command was negative for 2–3 consecutive steps while the fingers were mid-opening, the target finger speed should be at the 0.05 cap (i.e. consistent commands really do yield cap-speed opening in the target gripper).

```python
Wn = current_weights()
rows = []
for lab, o in [('train', otr), ('target', otg)]:
    for e in range(len(o)):
        X_ = o[e]; a_o = policy_act(W, X_); a_n = policy_act(Wn, X_)
        d = np.linalg.norm(X_[:, 10:13], axis=-1); g0 = X_[:, 60]; hq = X_[:, 13]; hg = X_[:, 6]
        win = (d > 0.04) & (d <= 0.07) & (np.arange(500) < 100) & (hq < 0.3) & (g0 < 0.036)
        turn = (d <= 0.04) & (hq < 1.4) & (hg < 0.05)
        rows.append((lab, e, win.sum(), (a_o[win, 7] < -0.3).mean() if win.sum() else np.nan, (a_n[win, 7] < -0.3).mean() if win.sum() else np.nan,
                     (a_o[:25, 7] < 0).mean(), (a_n[:25, 7] < 0).mean(), (np.sign(a_o[turn, 7]) == np.sign(a_n[turn, 7])).mean() if turn.sum() else np.nan, (a_n[turn, 7] < 0).mean() if turn.sum() else np.nan))
rb = pd.DataFrame(rows, columns=['env', 'ep', 'nwin', 'dec_old', 'dec_new', 'far_open_old', 'far_open_new', 'turn_sign_agree', 'turn_open_new'])
for env in ['train', 'target']:
    x_ = rb[rb.env == env]
    print(env, 'episodes', len(x_), '| window decisive: old mean', x_.dec_old.mean().round(2), 'new mean', x_.dec_new.mean().round(2), ' min new', x_.dec_new.min().round(2), ' #eps new<0.6:', int((x_.dec_new < 0.6).sum()), ' #eps improved:', int((x_.dec_new > x_.dec_old).sum()), '/', int(x_.dec_old.notna().sum()))
    print('   far(t<25) open-frac: old mean', x_.far_open_old.mean().round(2), 'new mean', x_.far_open_new.mean().round(2), ' max new', x_.far_open_new.max().round(2), ' | turn sign agreement mean', x_.turn_sign_agree.mean().round(2), ' turn open-frac new', x_.turn_open_new.mean().round(2))
print(rb[(rb.dec_new < 0.6)].round(2))
# premise check on target (excluding jammed eps 5, 14): finger speed after 2-3 consecutive negative commands mid-opening
rows = []
for e in [i for i in range(20) if i not in (5, 14)]:
    for t in range(3, 120):
        if 0.03 < d_tg_all[e, t] < 0.08 and 0.005 < gq0t[e, t] < 0.033:
            rows.append((int((a7t_[e, t-3:t] < 0).sum()), gqv0t[e, t]))
dft = pd.DataFrame(rows, columns=['nneg3', 'qvel'])
print('target (non-jammed) mid-opening finger speed by #negative commands in last 3 steps:'); print(dft.groupby('nneg3').agg(n=('qvel', 'size'), qvel_mean=('qvel', 'mean'), qvel_q75=('qvel', lambda v: np.quantile(v, 0.75))).round(4))
```