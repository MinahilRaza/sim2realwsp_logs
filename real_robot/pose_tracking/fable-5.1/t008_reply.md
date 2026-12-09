HYPOTHESIS: the real arm's joint motion deviates from the reference the policy expects (lag/lead or tracking error of the SDK-executed trajectory), so the policy's actions play out differently and it overshoots/oscillates around the goal

The logs match the npz observations exactly, so I can use all environment columns. Now I plot, for one rollout per goal in the target data and the matching training rollouts 0–3, the fingertip distance to the goal, the per-joint measured position versus the wrapper reference, and the arm actions, and I quantify the tracking lag (cross-correlation shift between reference and measured joints) and the tracking error in both environments. Confirmation: in target rollouts the measured joints follow the reference with a visibly different lag or error than in training, and the distance trace oscillates instead of settling.

```python
def lag_estimate(ref, q, dt=0.02, maxlag=25):
    # find shift k (steps) minimizing mean squared error between ref[t] and q[t+k]
    best=None
    for k in range(0, maxlag):
        e = np.nanmean((ref[:len(ref)-k] - q[k:])**2)
        if best is None or e<best[1]: best=(k,e)
    return best

J = ['sh0','sh1','el0','el1','wr0','wr1']
fig, axes = plt.subplots(4, 3, figsize=(18, 16))
for gi in range(4):
    e = gi  # target rollout of chain 0
    df = logs[e]; L = tg['length'][e]
    t = tg['t'][e,:L]
    dist = df['dist_tip_goal'].values[:L].astype(float)
    ax = axes[gi,0]; ax.plot(t, dist, label=f'target r{e}')
    # training rollout gi
    Lt = tr['length'][gi]
    err5 = tr['obs'][gi,:Lt, OBS_FIELDS['hist5_err5']]
    ax.plot(np.arange(Lt)*0.02, np.linalg.norm(err5,axis=1)/5, label=f'train r{gi}')
    ax.axhline(0.05, color='k', ls=':'); ax.set_ylim(0,1.0); ax.set_title(f'goal {gi} dist'); ax.legend(); ax.grid()
    ax = axes[gi,1]
    for j in range(6):
        ax.plot(t, df[f'arm_q[{j}]'].values[:L].astype(float), color=f'C{j}', label=J[j])
        ax.plot(t, df[f'arm_ref_q[{j}]'].values[:L].astype(float), color=f'C{j}', ls='--')
    ax.set_title('target: arm_q (solid) vs arm_ref_q (dashed)'); ax.grid(); ax.legend(ncol=3)
    ax = axes[gi,2]
    for j in range(6):
        ax.plot(np.arange(Lt)*0.02, tr['arm_q'][gi,:Lt,j], color=f'C{j}', label=J[j])
        ax.plot(np.arange(Lt)*0.02, tr['reference_q'][gi,:Lt,j], color=f'C{j}', ls='--')
    ax.set_title('train: arm_q vs reference_q'); ax.grid()
plt.tight_layout(); plt.savefig('/work/compare_goal_traces.png', dpi=80)

print("Target: lag (steps) and RMS tracking error per joint, per rollout")
for e in range(20):
    df = logs[e]; L = tg['length'][e]
    row=[]
    for j in range(6):
        ref = df[f'arm_ref_q[{j}]'].values[:L].astype(float); q = df[f'arm_q[{j}]'].values[:L].astype(float)
        k,_ = lag_estimate(ref,q); row.append(f"{J[j]}:k={k} rms={np.sqrt(np.nanmean((ref-q)**2)):.3f}")
    print(e, tg['goal_id'][e], ' '.join(row))
print("Training: lag and RMS, rollouts 0-5")
for e in range(6):
    L = tr['length'][e]; row=[]
    for j in range(6):
        ref = tr['reference_q'][e,:L,j]; q = tr['arm_q'][e,:L,j]
        k,_ = lag_estimate(ref,q); row.append(f"{J[j]}:k={k} rms={np.sqrt(np.nanmean((ref-q)**2)):.3f}")
    print(e, ' '.join(row))
```