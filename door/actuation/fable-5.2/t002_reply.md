HYPOTHESIS: The target environment makes the handle or door mechanically harder to move (stiffer handle spring, more friction, or heavier door), so in 9 of 20 episodes the arm stalls with the handle at about 1.1 rad and the door at about 0.04 rad instead of fully opening.

The first comparison shows target success is 11/20 against 19/20 for the same initial states in training, and even the successful target episodes have lower returns (about 300 vs 370), so everything is slower. The failures are remarkably uniform: the handle stops near 1.03-1.16 rad and the hinge near 0.035-0.06 rad, while reaching is fine (minimum distance to handle about 1 cm). That points to a stall during the turn/pull phase rather than a reaching problem. Next I will compare time traces for matched episodes: handle angle, hinge angle, distance to handle, and action magnitudes at selected timesteps, for a failing episode and a succeeding one. If the target trajectories match training until the handle starts turning and then lag, a force/resistance change is confirmed; if they diverge earlier, I need a different explanation.

```python
def trace(ep, steps=(0,20,40,60,80,100,120,140,160,180,200,250,300,350,400,450,499)):
    out = []
    for t in steps:
        o1, o2 = tr['obs'][ep, t], tg['obs'][ep, t]
        out.append(dict(t=t,
            tr_d=np.linalg.norm(o1[10:13]), tg_d=np.linalg.norm(o2[10:13]),
            tr_handle=o1[13], tg_handle=o2[13], tr_hinge=o1[6], tg_hinge=o2[6],
            tr_grip=o1[60], tg_grip=o2[60],
            tr_amax=np.abs(tr['actions'][ep, t, :7]).max(), tg_amax=np.abs(tg['actions'][ep, t, :7]).max(),
            tr_ag=tr['actions'][ep, t, 7], tg_ag=tg['actions'][ep, t, 7]))
    return pd.DataFrame(out).round(3)

for ep in (2, 4, 0, 6):
    print('=== episode', ep, 'train success', int(tr['success'][ep]), 'target success', int(tg['success'][ep]))
    print(trace(ep).to_string(index=False))

# first timestep where trajectories diverge noticeably (joint positions)
for ep in range(20):
    dq = np.abs(tr['obs'][ep, :, 14:21] - tg['obs'][ep, :, 14:21]).max(axis=1)
    first = int(np.argmax(dq > 0.02)) if (dq > 0.02).any() else -1
    t_h_tr = int(np.argmax(np.abs(tr['obs'][ep, :, 13]) > 0.05)) if (np.abs(tr['obs'][ep, :, 13]) > 0.05).any() else -1
    t_h_tg = int(np.argmax(np.abs(tg['obs'][ep, :, 13]) > 0.05)) if (np.abs(tg['obs'][ep, :, 13]) > 0.05).any() else -1
    t_o_tr = int(np.argmax(tr['obs'][ep, :, 6] > 0.3)) if (tr['obs'][ep, :, 6] > 0.3).any() else -1
    t_o_tg = int(np.argmax(tg['obs'][ep, :, 6] > 0.3)) if (tg['obs'][ep, :, 6] > 0.3).any() else -1
    print(f'ep {ep:2d} first joint divergence>0.02 at t={first:4d} | handle starts turning train {t_h_tr:4d} target {t_h_tg:4d} | door open train {t_o_tr:4d} target {t_o_tg:4d} | dq at t=10: {dq[10]:.4f}, t=30: {dq[30]:.4f}')
```