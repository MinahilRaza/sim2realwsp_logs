HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed. The policy then (1) closes the gripper too early and too high because it reads its low joint_vel as "arriving", and (2) releases the carton with the hand lagging in x, so it lands nearer the compartment's +x edge.

During carry the arm is mostly saturated in both environments (mean |a| 0.65–0.97; joints 2, 5, 6 saturated >70%), and the hand moves at 0.64× training speed (5.7 vs 8.9 mm/step). So, as in the approach, no output-gain edit can restore the carry path. The physically available lever is the release decision. best_1 already shifts it later by 1–4 steps on every recorded target release, moving the landing a few millimetres to a cm toward the centre; that helps but does not fully fix x-lag cases like ep 13. I won't add a hand-designed release rule: it would add new behaviour rather than recalibrate the policy's own perception. Before finalising, I need the last robustness check of the arm side. Since joint_vel feeds all 8 outputs, I'll measure by phase how much best_1 changes the joint commands on all recorded target and training observations. Large changes in lift/carry/back-off would be a red flag; changes confined to approach would be consistent with the intended effect.

```python
def phase_labels(d_, e):
    ph = d_['phases'][e]; pf = d_['phase_first_step'][e]
    lab = np.full(500, 'approach', dtype=object)
    g = pf[1]
    if g >= 0: lab[g:] = 'grasped-prelift'
    if pf[2] >= 0: lab[pf[2]:] = 'lift/carry'
    if pf[4] >= 0: lab[pf[4]:] = 'placed/after'
    return lab
def arm_change(Wd, d_, E):
    rows = []
    for e in range(E):
        o = d_['obs'][e]; ao = policy_act(W, o); ae = policy_act(Wd, o); lab = phase_labels(d_, e)
        for t in range(1, 500):
            rows.append((lab[t], np.abs(ae[t, :7] - ao[t, :7]).mean(), np.abs(ao[t, :7]).mean(), float(np.sign(ae[t, 7]) != np.sign(ao[t, 7]))))
    df_ = pd.DataFrame(rows, columns=['phase', 'mean|da_arm|', 'mean|a_arm|', 'a7_signflip'])
    return df_.groupby('phase').mean().round(3).assign(n=df_.groupby('phase').size())
print('TARGET recorded'); print(arm_change(best1, dtg, 20))
print('TRAIN recorded'); print(arm_change(best1, dtr, 100))
```