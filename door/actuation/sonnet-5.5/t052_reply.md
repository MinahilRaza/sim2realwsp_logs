HYPOTHESIS: The target controller is about 0.56× as stiff and delays actions by 2 steps, so handle turning is force-limited and slow while the arm keeps following its posture-driven schedule; the policy then reads the pull-phase posture, which it keys on far more than the handle angle, and stops pushing at about 1.1 rad.

The causal test showed that the policy's output barely depends on `handle_qpos`, `hinge` or `h2e`, and almost entirely on posture groups. Swapping posture to training-matched values restored the training push intent. I'm resending the success-versus-failure comparison, which I still need. It tabulates, per target episode, the door and handle placement, yaw, arm start noise, and the reach, turn and open times. If failures cluster on a placement variable such as yaw or handle y, the stall is partly geometric and my fix must hold across placements. If success and failure are not separable by initial state, the dynamics alone drive the outcome. That would favour a dynamics-level fix, with the phase-cue rewiring as a fallback.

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