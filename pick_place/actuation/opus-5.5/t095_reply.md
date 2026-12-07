HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The anatomy shows how the delay changes closing. In training, the policy closes by dithering (5 on/off switches in the last 12 steps) and the fingers reach 50 mm at relz ≈ 4 cm. In the target the 2-step gripper delay turns this into one ~6-step close run (2 switches). That run starts at relz 10.6 cm with orig, so closure lands high. best_1 moves the run start down to 8.9 cm (high cases) or 6.3 cm (good cases). The policy has no memory, so it cannot see its queued gripper commands; the remaining lever would be a relz set-point shift. That is a threshold-type hack affecting all phases, which the task discourages. Before considering it, I need to know how much of the target failure budget the high closures actually explain. Target ep 5 and 19 failed despite releasing near the compartment, and I haven't attributed them yet. So I'll tabulate every target failure (final carton pose, hand distance, phases) next to its matched training episode.

```python
pf_tg = dtg['phase_first_step']; pf_tr = dtr['phase_first_step']
rows = []
for e in range(20):
    for nm, d_, pf in [('tg', dtg, pf_tg), ('tr', dtr, pf_tr)]:
        o = d_['obs'][e]; m = o[-1, 7:10]; ee = o[-1, 49:52]
        rows.append((e, nm, int(d_['success'][e]), *np.round(m, 3), round(float(np.linalg.norm(ee - m)), 3), round(float(tiltdeg(o[-1])), 0), *pf[e]))
F_ = pd.DataFrame(rows, columns=['e','env','succ','mx','my','mz','eef_d','tilt','reach','grasp','lift','carry','place','back'])
print(F_[(F_.e.isin(F_[(F_.env=='tg') & (F_.succ==0)].e)) | ((F_.env=='tr') & (F_.succ==0))].to_string())
```