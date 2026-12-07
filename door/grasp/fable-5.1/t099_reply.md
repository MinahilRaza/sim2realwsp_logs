HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during the opening window (so the fingers open at only ~1.7 mm/step on average), and making it open decisively there and/or slightly earlier restores the margin.

Units 87 and 240 switch robustly at d≈0.11–0.12 in both environments (q10–q90: 0.10–0.13), so they could trigger opening ~10 steps earlier — but that would expose the arm to finger states it never saw at 6.5–12 cm (the arm pathway reacted with |da|≈0.43, joint 3 up to +1.3 in that window), which I consider risky without a simulator. A safer alternative stays in-distribution: in the opening window the policy's a7 flips sign every few steps (e.g. −0.54, −0.64, −0.06, −1, −0.35, −1, +0.09, −0.85, +0.46 …), and since the gripper integrates sign(a7), the fingers open at ~1.7 mm/step although they could run at 2.5 mm/step even under the target cap. I now test in the training data whether finger speed indeed depends on the consistency of recent gripper commands (qvel vs number of negative a7 in the last 3 steps), which would confirm that a decisive "open" command in the window speeds the fingers up in both environments.

```python
gq0 = fld(otr, 'gripper_qpos')[..., 0]; gqv0 = fld(otr, 'gripper_qvel')[..., 0]
a7s = atr[..., 7]
rows = []
for e in range(100):
    for t in range(3, 499):
        d = d_all[e, t]
        if 0.03 < d < 0.08 and 0.003 < gq0[e, t] < 0.033:   # fingers in the middle of opening
            nneg = int((a7s[e, t-3:t] < 0).sum()); strong = int((a7s[e, t-3:t] < -0.5).sum())
            rows.append((nneg, strong, gqv0[e, t], gq0[e, t+1] - gq0[e, t]))
df = pd.DataFrame(rows, columns=['nneg3', 'nstrong3', 'qvel', 'dq'])
print(df.groupby('nneg3').agg(n=('qvel', 'size'), qvel=('qvel', 'mean'), dq=('dq', 'mean')).round(4))
print(df.groupby('nstrong3').agg(n=('qvel', 'size'), qvel=('qvel', 'mean'), dq=('dq', 'mean')).round(4))
# same for target
rows = []
gq0t = fld(otg, 'gripper_qpos')[..., 0]; gqv0t = fld(otg, 'gripper_qvel')[..., 0]; a7t_ = atg[..., 7]; d_tg_all = np.linalg.norm(fld(otg, 'handle_to_eef_pos'), axis=-1)
for e in range(20):
    for t in range(3, 499):
        if 0.03 < d_tg_all[e, t] < 0.08 and 0.003 < gq0t[e, t] < 0.033:
            rows.append((int((a7t_[e, t-3:t] < 0).sum()), gqv0t[e, t], gq0t[e, t+1] - gq0t[e, t]))
dft = pd.DataFrame(rows, columns=['nneg3', 'qvel', 'dq'])
print('target:'); print(dft.groupby('nneg3').agg(n=('qvel', 'size'), qvel=('qvel', 'mean'), dq=('dq', 'mean')).round(4))
```