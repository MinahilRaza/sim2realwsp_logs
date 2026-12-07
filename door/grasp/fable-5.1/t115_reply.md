HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

Side effects are confined: only two training episodes get slightly more opening in the first 25 steps (0.40→0.56; their fingers barely closed in the original anyway), the average early opening decreases, the arm actions are bit-identical, and once the door is open the command is a firm hold (+1.0) in every episode — which also addresses the target ep1 failure where the door drifted back from 0.303 to 0.271 with open fingers. Two last checks of the gripper schedule: (i) decisiveness specifically while the fingers are mid-opening (0.005–0.033), the stretch where cap-speed matters most, and (ii) the distance at which the edited policy first commands a decisive open per episode, which must stay at the policy's own onset (~5–7 cm) and not move into the untrained 6.5–12 cm region.

```python
rows = []
for lab, o in [('train', otr), ('target', otg)]:
    for e in range(len(o)):
        X_ = o[e]; a_o = policy_act(W, X_); a_n = policy_act(Wn, X_)
        d = np.linalg.norm(X_[:, 10:13], axis=-1); g0 = X_[:, 60]; hq = X_[:, 13]
        mid = (g0 > 0.005) & (g0 < 0.033) & (np.arange(500) < 100) & (np.arange(500) > 20) & (hq < 0.3) & (d < 0.08)
        app = (np.arange(500) > 10) & (np.arange(500) < 100) & (hq < 0.3)
        f_old = np.where(app & (a_o[:, 7] < -0.3))[0]; f_new = np.where(app & (a_n[:, 7] < -0.3))[0]
        # first sustained decisive open: two consecutive decisive steps
        def first_sustained(idx):
            for i in range(len(idx) - 1):
                if idx[i+1] == idx[i] + 1: return idx[i]
            return None
        to, tn = first_sustained(f_old), first_sustained(f_new)
        rows.append((lab, e, mid.sum(), (a_o[mid, 7] < -0.3).mean() if mid.sum() else np.nan, (a_n[mid, 7] < -0.3).mean() if mid.sum() else np.nan, (a_n[mid, 7] < 0).mean() if mid.sum() else np.nan,
                     d[to] if to is not None else np.nan, d[tn] if tn is not None else np.nan, to, tn))
rc = pd.DataFrame(rows, columns=['env', 'ep', 'nmid', 'dec_old', 'dec_new', 'open_new', 'd_onset_old', 'd_onset_new', 't_onset_old', 't_onset_new'])
for env in ['train', 'target']:
    x_ = rc[rc.env == env]
    print(env, 'mid-opening decisive old', x_.dec_old.mean().round(2), 'new', x_.dec_new.mean().round(2), ' new open-frac', x_.open_new.mean().round(2), ' min new decisive', x_.dec_new.min().round(2))
    print('   onset distance of sustained decisive open: old med', x_.d_onset_old.median().round(3), 'q90', x_.d_onset_old.quantile(0.9).round(3), 'max', x_.d_onset_old.max().round(3), ' | new med', x_.d_onset_new.median().round(3), 'q90', x_.d_onset_new.quantile(0.9).round(3), 'max', x_.d_onset_new.max().round(3))
    print('   onset time: old med', x_.t_onset_old.median(), ' new med', x_.t_onset_new.median(), ' #eps with new onset d>0.08:', int((x_.d_onset_new > 0.08).sum()))
print(rc[rc.d_onset_new > 0.08].round(3))
```