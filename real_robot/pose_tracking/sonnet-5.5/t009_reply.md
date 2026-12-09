HYPOTHESIS: The real arm command path adds delay and dynamics the policy was not trained for (SDK dead time, 10 Hz sending of lookahead trajectories, and a slightly slow 46 Hz loop), so the policy's feedback loop oscillates or fails to settle.

The loop runs at about 21.9 ms per step instead of 20 ms, arm commands go out about every 109 ms with a 0.2 s duration, and the hold gate never latched in any target rollout. Next I will plot fingertip distance, fingertip speed and arm actions over time for target rollouts against training rollouts on the same goals, and check how often the hold gate was active in training. A sustained limit cycle in distance and actions would support the delay hypothesis, while a constant offset would point to a bias in observation or actuation instead.

```python
S = OBS_FIELDS
def dist_speed(D, i):
    n = D['length'][i]
    o = D['obs'][i,:n]
    err = o[:, S['hist5_err5']]/5
    v = o[:, S['hist5_tip_vel']]
    return np.linalg.norm(err,axis=1), np.linalg.norm(v,axis=1), err
fig, axes = plt.subplots(8, 2, figsize=(18, 22))
for gid in range(4):
    tr_i = [i for i in range(100) if tr['goal_id'][i]==gid]
    tg_i = [i for i in range(20) if tg['goal_id'][i]==gid]
    d,v,_ = dist_speed(tr, tr_i[0])
    t = np.arange(len(d))*0.02
    axes[2*gid,0].plot(t,d); axes[2*gid,0].set_title(f'train goal {gid} dist')
    axes[2*gid+1,0].plot(t,v); axes[2*gid+1,0].set_title(f'train goal {gid} speed')
    for i in tg_i:
        d,v,_ = dist_speed(tg, i)
        t = tg['t'][i,:len(d)]
        axes[2*gid,1].plot(t,d); axes[2*gid+1,1].plot(t,v)
    axes[2*gid,1].set_title(f'target goal {gid} dist'); axes[2*gid+1,1].set_title(f'target goal {gid} speed')
    for k in (0,1):
        axes[2*gid,k].set_ylim(0,0.5); axes[2*gid+1,k].set_ylim(0,1.0); axes[2*gid,k].axhline(0.05,c='k',ls='--'); axes[2*gid+1,k].axhline(0.2,c='k',ls='--')
        axes[2*gid,k].set_xlim(0,9); axes[2*gid+1,k].set_xlim(0,9)
plt.tight_layout(); plt.savefig('/work/dist.png', dpi=70)
print('train hold frac', np.nanmean(tr['hold_held']), tr['hold_held'].sum(), [int(tr['hold_held'][i].any()) for i in range(100)].count(1))
for i in range(20):
    d,v,e = dist_speed(tg,i)
    n=len(d); last = slice(max(0,min(n,400)-50), min(n,400))
    late = slice(max(0,n-100), n)
    print(i, tg['goal_id'][i], f"n={n} d_start {d[0]:.3f} d_min {d.min():.3f} late d mean {d[late].mean():.3f} min {d[late].min():.3f} max {d[late].max():.3f} v mean {v[late].mean():.3f} err_mean {np.round(e[late].mean(0),3)} err_std {np.round(e[late].std(0),3)}")
```


Let me view the plot after.


Note: I can't view images directly... Actually, can I? The output is only text from python. So plots are not visible to me. I'll rely on numbers.

Let me just output numbers.

Let me send the code.HYPOTHESIS: The real arm command path adds delay and dynamics the policy was not trained for (SDK dead time, 10 Hz lookahead trajectories, a 46 Hz loop), so the policy's feedback loop oscillates or fails to settle.

The loop runs at about 21.9 ms per step instead of 20 ms, arm commands go out about every 109 ms, and the hold gate never latched in any target rollout. Next I will summarise fingertip distance, speed and error direction late in each target rollout, and compare with the same goals in training, including how often the hold gate was active there. A large spread of the error around its mean would indicate an oscillation, while a stable non-zero mean error would indicate a bias in observation or actuation instead.

```python
S = OBS_FIELDS
def dist_speed(D, i):
    n = D['length'][i]
    o = D['obs'][i,:n]
    err = o[:, S['hist5_err5']]/5
    v = o[:, S['hist5_tip_vel']]
    return np.linalg.norm(err,axis=1), np.linalg.norm(v,axis=1), err
def summ(D,i,label):
    d,v,e = dist_speed(D,i)
    n=len(d); late = slice(max(0,n-100), n)
    sp = ' '.join(f"{d[k]:.2f}" for k in range(0,n,25))
    print(label, i, D['goal_id'][i], f"n={n} d0 {d[0]:.2f} dmin {d.min():.3f} late: d {d[late].mean():.3f} [{d[late].min():.3f},{d[late].max():.3f}] v {v[late].mean():.3f}/{v[late].max():.2f} err {np.round(e[late].mean(0),3)} std {np.round(e[late].std(0),3)}")
    print('     d every 0.5s:', sp[:200])
print('train hold: frac', np.nanmean(tr['hold_held']), 'rollouts with hold', sum(tr['hold_held'][i].any() for i in range(100)), 'success', tr['success'].sum())
for i in range(4): summ(tr,i,'TRAIN')
for i in range(20): summ(tg,i,'TARG')
```