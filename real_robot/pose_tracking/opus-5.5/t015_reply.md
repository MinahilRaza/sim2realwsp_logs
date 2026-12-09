HYPOTHESIS: In the target environment the arm really oscillates around the goal after reaching it. The cause is the different command path (arm commands sent only every ~0.11 s as 0.2 s SDK trajectories to a 0.2 s-ahead predicted reference; the real arm needs ~0.04–0.06 s before it moves and reaches 50% of a 0.2 s step after 0.128 s), which adds lag the policy's near-goal feedback was not tuned for.

The step test shows the real arm's single-command response: dead time ~0.04–0.06 s, then a ramp lasting about the trajectory duration. For 0.2 s commands, 50% is reached at 0.128 s and 90% at 0.194 s; for 0.1 s commands, 50% at 0.077 s. Next I will measure the end-to-end lag from the reference generator output to the measured joints in both environments, by finding the time shift that best aligns `arm_q` with `reference_q` / `arm_ref_q` during motion. I will also check the hold-gate state in training and the oscillation frequency and which joints oscillate in the target. A target lag well above training's would confirm the delay hypothesis, and the oscillation period should match roughly 4× the loop delay.

```python
def best_lag(ref, q, maxlag=25):
    # ref, q: [L,6]; find s>=0 such that q[k+s] ~ ref[k]
    errs=[]
    for s in range(maxlag):
        a=ref[:len(ref)-s]; b=q[s:]
        errs.append(np.mean((a-b)**2))
    return int(np.argmin(errs)), np.array(errs)
print('TRAIN (arm_q end of step k vs reference_q end of step k)')
for e in [1,2,3,4,5,6,7,8,9,10]:
    L=int(tr['length'][e]); ref=tr['reference_q'][e,:L]; q=tr['arm_q'][e,:L]
    s,errs=best_lag(ref,q)
    print(e, 'lag steps', s, 'rms@0 %.4f rms@best %.4f'%(np.sqrt(errs[0]),np.sqrt(errs[s])), 'hold_held frac %.2f'%tr['hold_held'][e,:L].mean())
print('TARGET (arm_q of row k+1 = end of step k, vs arm_ref_q row k)')
for k in [1,2,5,6,9,10,13,14,17,18]:
    dfk=logs[k]; ref=dfk[[f'arm_ref_q[{i}]' for i in range(6)]].values; q=dfk[[f'arm_q[{i}]' for i in range(6)]].values
    ref=ref[:-1]; q=q[1:]
    ok=np.isfinite(ref).all(1)&np.isfinite(q).all(1); ref=ref[ok]; q=q[ok]
    s,errs=best_lag(ref,q)
    print(k, 'lag steps', s, 'rms@0 %.4f rms@best %.4f'%(np.sqrt(errs[0]),np.sqrt(errs[s])))
```