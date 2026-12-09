HYPOTHESIS: two causes — (a) near the goal the real arm's extra lag/tracking error turns the policy's fine corrections into a sustained oscillation (fingertip speed 0.3–0.8 m/s in the last second vs <0.1 m/s in training) so it never "holds"; (b) the policy with the body frozen stops 0.04–0.07 m short of the goal (goal 0 fails even in training), presumably because it was trained to use body motion for the final approach

Targets for goals 1–3 reach dmin 0.012–0.04 m early (step ~40–130) but then keep moving with 0.3–0.8 m/s speed and 0.04–0.07 m distance, while the training rollouts settle at 0.04–0.05 m with speed <0.1 m/s; goal 0 stops ~0.07 m short in both environments. I now look at the oscillation itself: distance, speed, joint positions, reference and actions over time in a target rollout after it first reaches the goal, estimate the oscillation period and which joints oscillate, and compare the policy's action variability near the goal in both environments. Confirmation of (a): a periodic limit cycle at a few Hz in joints/actions with the arm lagging the reference; confirmation of (b): body commands far from neutral near the goal while the body does not move.

```python
e = 1; df = logs[e]; L = tg['length'][e]
dist = df['dist_tip_goal'].values[:L].astype(float)
tipv = tg['obs'][e,:L,OBS_FIELDS['hist5_tip_vel']]; spd = np.linalg.norm(tipv,axis=1)
acts = tg['actions'][e,:L]
fig, axes = plt.subplots(4,1, figsize=(14,14), sharex=True)
t = np.arange(L)*0.02
axes[0].plot(t, dist, label='dist'); axes[0].plot(t, spd, label='speed'); axes[0].axhline(0.05, ls=':', c='k'); axes[0].axhline(0.2, ls=':', c='r'); axes[0].legend(); axes[0].grid(); axes[0].set_ylim(0,0.8)
for j in range(6):
    axes[1].plot(t, df[f'arm_q[{j}]'].values[:L].astype(float)-df[f'arm_q[{j}]'].values[L-1].astype(float), c=f'C{j}', label=J[j])
    axes[1].plot(t, df[f'arm_ref_q[{j}]'].values[:L].astype(float)-df[f'arm_q[{j}]'].values[L-1].astype(float), c=f'C{j}', ls='--')
axes[1].legend(ncol=6); axes[1].grid(); axes[1].set_ylim(-0.5,0.5); axes[1].set_title('q (solid) and ref (dashed), relative to final q')
for j in range(9):
    axes[2].plot(t, acts[:,j], c=f'C{j}', label=f'a{j}')
axes[2].legend(ncol=9); axes[2].grid(); axes[2].set_title('actions')
for j in range(6):
    axes[3].plot(t, df[f'arm_qd[{j}]'].values[:L].astype(float), c=f'C{j}', label=J[j])
axes[3].grid(); axes[3].set_title('arm_qd')
plt.savefig('/work/target_r1_timeseries.png', dpi=80)

# oscillation: spectrum of tip velocity components after step 150
from scipy.signal import periodogram
seg = tipv[150:L]
for k in range(3):
    f, P = periodogram(seg[:,k]-seg[:,k].mean(), fs=50)
    print(f"tip_vel[{k}] peak freq {f[np.argmax(P)]:.2f} Hz, std {seg[:,k].std():.3f}")
for j in range(6):
    qd = df[f'arm_qd[{j}]'].values[150:L].astype(float)
    f, P = periodogram(qd-qd.mean(), fs=50)
    print(f"{J[j]} qd peak {f[np.argmax(P)]:.2f} Hz std {qd.std():.3f}; action a{j} std {acts[150:,j].std():.3f}")
# training rollout 1 near goal: action std
Lt = tr['length'][1]
print("train r1 action std after step 150:", tr['actions'][1,150:Lt,:6].std(axis=0).round(3), "qd std:", tr['arm_qd'][1,150:Lt].std(axis=0).round(3))
print("target r1 body actions near goal mean:", acts[150:,6:].mean(axis=0).round(2), " train r1:", tr['actions'][1,150:Lt,6:].mean(axis=0).round(2))
print("target r0 (goal0) body actions mean after 300:", tg['actions'][0,300:tg['length'][0],6:].mean(axis=0).round(2), " train r0:", tr['actions'][0,300:400,6:].mean(axis=0).round(2))
```