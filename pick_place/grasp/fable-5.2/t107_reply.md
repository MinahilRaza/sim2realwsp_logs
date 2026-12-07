HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers have not caught the carton when the hand reaches grasp height; the hand then keeps descending until the palm bumps the carton top (disturbing it) and lifts with open fingers, and the release also finishes ~13 steps late.

On the 20 recorded target episodes the saved edit moves the finger arrival from a median 6 steps after the reversal to a median 3.5 steps before it. Nineteen of 20 arrive no later than 4 steps after (seed 0 is still 7 late, a narrow 37 mm grasp with a late closing drive), and all 20 keep at least 6 mm clearance when passing the carton top. The arrival-window reasoning rests on the claim that the lift is triggered by the hand being stopped, not by the finger state or a clock, so I want causal evidence for it from forward passes. On training states at the reversal I will swap in, one group at a time, the joint velocities and accelerations from six steps earlier (hand still descending), an open and still gripper, and the carton-relative position from six steps earlier, and see which substitution removes the lift command on joints 1 and 3. If the joint velocity and acceleration inputs carry it and the gripper inputs do not, the mechanism is confirmed. I will also put numbers on the arm slow-down alternative (how saturated the arm commands are and how long episodes would take).

```python
def lift_cf(dd, eps_, trevs, lagk=6):
    rows = []
    for i, e in enumerate(eps_):
        trv = int(trevs[i])
        for dt in [0, 1, 2]:
            t = trv + dt; o = dd['obs'][e, t].copy(); oe = dd['obs'][e, t - lagk - dt].copy()   # earlier state: still descending
            variants = {'orig': o}
            v1 = o.copy(); v1[35:42] = oe[35:42]; variants['joint_vel from descent'] = v1
            v2 = o.copy(); v2[42:49] = oe[42:49]; variants['joint_acc from descent'] = v2
            v3 = o.copy(); v3[35:49] = oe[35:49]; variants['joint_vel+acc from descent'] = v3
            v4 = o.copy(); v4[60] = 0.0399; v4[61] = -0.0399; v4[62:64] = 0; variants['gripper open and still'] = v4
            v5 = o.copy(); v5[62:64] = 0; variants['gripper velocity zero'] = v5
            v6 = o.copy(); v6[0:3] = oe[0:3]; variants['carton-relative pos from descent'] = v6
            v7 = o.copy(); v7[14:35] = oe[14:35]; v7[49:60] = oe[49:60]; variants['arm pose from descent'] = v7
            for nm_, ov in variants.items():
                p = pre_out(W0d, ov[None])[0]; rows.append(dict(variant=nm_, dt=dt, a1=p[1], a3=p[3], lift=(p[1] < 0) and (p[3] < 0), a7=p[7]))
    df = pd.DataFrame(rows)
    return df.groupby('variant', sort=False).agg(a1=('a1', 'mean'), a3=('a3', 'mean'), a1_neg=('a1', lambda x: (x < 0).mean()), a3_neg=('a3', lambda x: (x < 0).mean()), a7=('a7', 'mean'))
print('TRAIN states at reversal .. reversal+2 (n=%d episodes): lift command = a1<0 and a3<0' % len(eps_v))
print(lift_cf(trD, eps_v, trev_v).round(2).to_string())
# arm slow-down alternative: saturation of the arm commands in the approach (k=30..3) and transit, and timing budget
sat = []; mag = []
for i, e in enumerate(eps_v):
    P_ = trD['PRE'][e, max(int(trev_v[i])-30, 1):int(trev_v[i])-2, :7]; sat.append((np.abs(P_) > 1).mean(0)); mag.append(np.median(np.abs(P_), 0))
print('arm pre-activations in the last 30 approach steps: share |pre|>1 per joint', np.mean(sat, 0).round(2), '; median |pre| per joint', np.mean(mag, 0).round(2))
place_first = pfs_tr[:, 4]; pf = place_first[place_first >= 0]
print('train: first place step median %d, p90 %d ; x3.1 -> median %d, p90 %d ; share of placed episodes that would exceed 500 steps at 3.1x: %.2f' % (np.median(pf), np.quantile(pf, .9), np.median(pf)*3.1, np.quantile(pf, .9)*3.1, (pf*3.1 > 500).mean()))
```