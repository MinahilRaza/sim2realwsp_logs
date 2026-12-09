HYPOTHESIS: in the target environment the policy's near-goal corrections and the real arm's lagged response form a 4.6 Hz closed-loop limit cycle (joint velocity std 5–10x training, action std 5x), so the fingertip keeps moving and never satisfies the hold criterion; additionally the policy's final offset (0.04–0.07 m) is marginal because it expects body motion it does not get

The oscillation is a clean 4.6 Hz cycle (period ≈ 0.22 s ≈ 11 policy steps) present in all joints, strongest in wr1/el1, and the policy's own arm actions oscillate with it (std 0.05–0.14 vs 0.005–0.025 in training). To decide whether the policy drives the loop or merely reacts to an actuator artefact, I zoom in on a window near the goal and compare the amplitude and phase of: the action, the wrapper reference, the sent command, and the measured joint; and I check the cross-correlation lag between policy action and joint velocity. If the reference and action oscillate with amplitude comparable to the joint (and lead it), the policy is an active part of the loop and reducing its feedback gain or adding anticipation should break the cycle; if the reference is nearly flat while q oscillates, the SDK execution itself is the source.

```python
e = 1; df = logs[e]; L = tg['length'][e]
w = slice(220, 300)
t = np.arange(L)*0.02
fig, axes = plt.subplots(3,1, figsize=(14,10), sharex=True)
for ax, j in zip(axes, [5, 3, 2]):
    q = df[f'arm_q[{j}]'].values[:L].astype(float); ref = df[f'arm_ref_q[{j}]'].values[:L].astype(float)
    sent = df[f'sent_arm[{j}]'].values[:L].astype(float); des = df[f'policy_arm_des[{j}]'].values[:L].astype(float)
    goal_ = df[f'arm_ref_goal[{j}]'].values[:L].astype(float)
    ax.plot(t[w], q[w], 'k-', label='arm_q'); ax.plot(t[w], ref[w], 'b--', label='arm_ref_q'); ax.plot(t[w], sent[w], 'g-', label='sent_arm (pred +0.2s)')
    ax.plot(t[w], des[w], 'r:', label='policy_arm_des'); ax.plot(t[w], goal_[w], 'm-.', label='ref goal (filtered)')
    ax.set_title(J[j]); ax.legend(ncol=5); ax.grid()
plt.savefig('/work/target_r1_zoom.png', dpi=80)
# amplitude (std) over window 150:L of each signal per joint
print("std over steps 150-L, per joint: action-des, filtered goal, ref_q, sent, q")
for j in range(6):
    q = df[f'arm_q[{j}]'].values[150:L].astype(float); ref = df[f'arm_ref_q[{j}]'].values[150:L].astype(float)
    sent = df[f'sent_arm[{j}]'].values[150:L].astype(float); des = df[f'policy_arm_des[{j}]'].values[150:L].astype(float)
    goal_ = df[f'arm_ref_goal[{j}]'].values[150:L].astype(float)
    print(f"{J[j]}: des {des.std():.3f} goal {goal_.std():.3f} ref {ref.std():.3f} sent {sent.std():.3f} q {q.std():.3f}   mean(q-ref)={np.mean(q-ref):+.3f}")
# cross-correlation between policy_arm_des (detrended) and q for wr1
def xcorr_lag(a, b, maxlag=15):
    a = a - a.mean(); b = b - b.mean(); out=[]
    for k in range(-maxlag, maxlag+1):
        if k>=0: c = np.corrcoef(a[:len(a)-k], b[k:])[0,1]
        else: c = np.corrcoef(a[-k:], b[:len(b)+k])[0,1]
        out.append((k,c))
    return out
for j in [5,3,2]:
    des = df[f'policy_arm_des[{j}]'].values[150:L].astype(float); q = df[f'arm_q[{j}]'].values[150:L].astype(float)
    xc = xcorr_lag(des, q); k,c = max(xc, key=lambda x: x[1])
    print(f"{J[j]}: max corr(des[t], q[t+k]) at k={k} steps, corr={c:.2f};  corr at k=0: {dict(xc)[0]:.2f}")
```