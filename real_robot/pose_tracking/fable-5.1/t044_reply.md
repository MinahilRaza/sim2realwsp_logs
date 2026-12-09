HYPOTHESIS: cause (1) velocity-feedback instability (policy's high-pass velocity readout + SDK follower lag), fixed by low-passing (B), down-scaling (A) or both (C); cause (2) weak static error feedback leaves 3–7 cm offsets

In the sim control all three candidates reproduce the recorded training success exactly (22/25) while the original is pessimistically unstable there, so the edits also remove the surrogate's marginal oscillation without hurting the approach. To choose among A/B/C on grounds of understanding rather than identical surrogate scores, I quantify what each does to the linearized velocity pathway: Jacobians of the edited networks at the same near-goal operating points, giving the gain at 4.6 Hz (where the cycle lives) and at 1 Hz (slow damping/lead the policy relies on) for the joint-velocity and fingertip-velocity channels, plus approach metrics (time to reach 0.05 m, overshoot, action smoothness) from the surrogate runs. Confirmation: B cuts the 4.6 Hz gain substantially while preserving the 1 Hz gain (the targeted change), A cuts both, C cuts the 4.6 Hz gain most; the approach metrics show whether removing the slow velocity gain (A) costs smoothness or speed.

```python
Js = {name: jacobian_fd(cands[name], pts) for name in ['orig','A0.25','B','C0.5']}
print("velocity pathway gains |G| at 4.6 Hz / 1 Hz (sum of |.| over the 6 arm outputs), per input channel")
for ch_name, colsets in [('qd', qd_cols), ('tip_vel', tv_cols)]:
    for c in (range(6) if ch_name=='qd' else range(3)):
        row=[]
        for name,Jm in Js.items():
            g46 = sum(abs(freq_gain(np.array([Jm[colsets[k][c], j] for k in range(6)]), 4.6)) for j in range(6))
            g1 = sum(abs(freq_gain(np.array([Jm[colsets[k][c], j] for k in range(6)]), 1.0)) for j in range(6))
            row.append(f"{name}: {g46:.3f}/{g1:.3f}")
        print(f"{ch_name}[{c}]: " + "  ".join(row))
# approach metrics from real-plant surrogate on the eval set (from run 40/41 results)
def approach_metrics(rb, name):
    d = rb['dist']; a = rb['act'][:,:,:6]
    first_near = np.array([np.argmax(d[:,i]<0.05) if (d[:,i]<0.05).any() else -1 for i in range(d.shape[1])])
    over = np.array([d[first_near[i]:, i].max() if first_near[i]>=0 else np.nan for i in range(d.shape[1])])
    smooth = np.abs(np.diff(a,axis=0)).mean()
    ok = first_near>=0
    print(f"{name:8s} reach<0.05 in {ok.mean()*100:.0f}% of cases, median first-near step {np.median(first_near[ok]):.0f}, median max dist after first near {np.nanmedian(over):.3f}, mean|Δa| {smooth:.4f}")
for name, rb in [('orig',res_orig),('A0.25',res_A),('B',res_B),('C0.5',res_C)]: approach_metrics(rb, name)
```