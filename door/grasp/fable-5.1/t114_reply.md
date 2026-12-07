HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening, so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed so the fingertip clears the lever, and closes firmly once the handle is turned.

Per-episode results support the edit: decisiveness in the opening window rises in 99/100 training and 20/20 target episodes (mean 0.45→0.83, 0.38→0.80; worst target episode 0.64), and the premise holds in the target gripper itself — after three consecutive negative commands the mid-opening finger speed is at the cap (mean 0.046, q75 0.050) versus 0.028 after two and ≈0 after one, so consistent commands translate directly into cap-speed opening. The far-phase opening fraction decreases on average, but one episode reaches 0.56 in the first 25 steps, so I check whether any episode's early-phase opening *increases* relative to the original (the one side effect that could disturb the finger "clock"), and I confirm that after the door is open the command stays "close/hold" everywhere (hinge > 0.3: no episode with a negative mean).

```python
rb['far_inc'] = rb.far_open_new - rb.far_open_old
print('episodes with far-phase opening increase > 0.1:'); print(rb[rb.far_inc > 0.1][['env', 'ep', 'far_open_old', 'far_open_new']].round(2))
print('max increase', rb.far_inc.max().round(2), ' mean change', rb.far_inc.mean().round(3))
# early time course for the episode with the largest far opening (new)
r = rb.sort_values('far_open_new', ascending=False).iloc[0]; o = otr if r.env == 'train' else otg; e = int(r.ep)
a_o = policy_act(W, o[e]); a_n = policy_act(Wn, o[e])
print(f'{r.env} ep{e} t<25: ' + ' '.join(f'{t}:g{o[e][t,60]:.3f} {a_o[t,7]:+.2f}>{a_n[t,7]:+.2f}' for t in range(0, 25, 2)))
# done phase: mean a7 new per episode when hinge > 0.3
done_means = []
for lab, o in [('train', otr), ('target', otg)]:
    for e in range(len(o)):
        m = o[e][:, 6] > 0.3
        if m.sum() > 10: done_means.append(policy_act(Wn, o[e][m])[:, 7].mean())
done_means = np.array(done_means); print('done-phase mean a7 (new) across episodes: min', done_means.min().round(2), 'mean', done_means.mean().round(2))
# overall action difference summary
X_ = otr.reshape(-1, 64); a_o = policy_act(W, X_); a_n = policy_act(Wn, X_)
print('arm actions identical:', np.abs(a_n[:, :7] - a_o[:, :7]).max(), ' a7 sign-flip fraction overall', (np.sign(a_n[:, 7]) != np.sign(a_o[:, 7])).mean().round(3))
```