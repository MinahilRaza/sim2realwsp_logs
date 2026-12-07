The causal test gives two findings.

1. **The policy ignores its task variables.** Replacing `handle_qpos`, `hinge`, `h2e`, or the door and handle positions with training values changes the output by under 0.1. Sweeping `handle_qpos` from 0 to 1.57 at the stall moves j1 by only about 0.24. The behaviour is driven by arm posture: `quat_site`, `cos`, `joint_pos`, `eef_quat` and `joint_vel`.
2. **Posture restores the training intent.** Swapping all posture groups to training-matched values moves the stall output [0.43, −0.22, 1.62] to roughly [0.96, 0.99, 1.02] for j0–j2, against the training push-phase intent [0.93, 1.21, 0.8]. So the stall is the policy emitting the pull-phase pattern for a pull-phase-looking posture while the handle is only at about 1.1 rad.

Before choosing between editing the dynamics-related inputs and rewiring the phase cue, I need to know what separates successful from failed target episodes. That covers the initial state (door placement and yaw, arm noise) and the early timeline. If failures cluster on a placement variable such as yaw or handle y, the stall is a geometric effect that the slower dynamics exposes. If not, it is the dynamics alone.

```python
def yaw_of(o0):
    v = o0[3:5] - o0[0:2]
    return np.arctan2(v[1], v[0])
rows = []
for e in range(20):
    o = tg['obs'][e]; otr = tr['obs'][e]
    d = np.linalg.norm(o[:,10:13],axis=1)
    t_reach = np.argmax(d<0.03) if (d<0.03).any() else -1
    t_h1 = np.argmax(o[:,13]>1.0) if (o[:,13]>1.0).any() else -1
    t_open = np.argmax(tg['is_success'][e]) if tg['is_success'][e].any() else -1
    rows.append(dict(ep=e, tgt_succ=int(tg['success'][e]), trn_succ=int(tr['success'][e]),
        dx=o[0,0], dy=o[0,1], hx=o[0,3], hy=o[0,4], hz=o[0,5], yaw=yaw_of(o[0]),
        qnoise=np.linalg.norm(o[0,14:21]-tr['obs'][:,0,14:21].mean(0)),
        t_reach=t_reach, t_h1=t_h1, t_open=t_open, h_end=o[-1,13], hinge_end=o[-1,6],
        h_max=o[:,13].max(), q1_at_h1=o[t_h1,15] if t_h1>=0 else np.nan, q0_at_h1=o[t_h1,14] if t_h1>=0 else np.nan))
df = pd.DataFrame(rows).sort_values(['tgt_succ','ep'])
print(df.round(3).to_string(index=False))
print()
for c in ['dx','dy','hx','hy','hz','yaw','qnoise','t_reach']:
    s = df[df.tgt_succ==1][c]; f = df[df.tgt_succ==0][c]
    print(f'{c:8s} succ mean {s.mean():.3f} (sd {s.std():.3f})  fail mean {f.mean():.3f} (sd {f.std():.3f})  |t|~{abs(s.mean()-f.mean())/np.sqrt(s.var()/len(s)+f.var()/len(f)+1e-12):.2f}')
# same on all 100 train eps
O0 = tr['obs'][:,0]
yaw_tr = np.arctan2(O0[:,4]-O0[:,1], O0[:,3]-O0[:,0])
st = tr['success'].astype(bool)
print('\ntrain 100 eps: yaw succ mean %.3f fail mean %.3f ; handle y succ %.3f fail %.3f ; fail eps %s' % (yaw_tr[st].mean(), yaw_tr[~st].mean(), O0[st,4].mean(), O0[~st,4].mean(), np.where(~st)[0]))
```