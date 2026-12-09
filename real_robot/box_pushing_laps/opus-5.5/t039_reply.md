HYPOTHESIS: The confirmed environment differences are the ±0.15 base-velocity clip and 2-4 times more command latency; the policy's own dynamics are a short low-pass (self-gain 0.5-0.9 per step, about 60 ms memory) and are identical in both environments. The extra laps come from a different state-visitation pattern (more sweep-left episodes, kicks and yaw overshoots) produced by the slower, delayed base. The fix must decide how strongly the policy commands the base relative to what the robot can do.

The last_action Jacobian is nearly the same in training and target and is a stable smoothing loop (self-gains 0.5-0.9 < 1), not a latch. So there is no hidden mode memory: the policy's behaviour is a smoothed static map of the geometry, and what changes is how the robot executes it. Before choosing between output-gain edits, I need to know how much each candidate would change what reaches the robot on recorded target states. For each target step I'll compare the realized command under (i) the current clip; (ii) a uniform 0.5 rescale of the three velocity rows, with last_action columns compensated so internal states match, giving exactly half the intended command; (iii) 0.35 and 0.25 rescales. I'll report the share of steps where the twist direction changes by more than 10°, and the mean speed. If (ii) changes the direction in only a small share of steps, it is a minor correction and I will need something that addresses latency-driven overshoot as well.

```python
def realized(raw, s):
    return np.clip(0.3*np.clip(s*raw[:,:3],-1,1),-0.15,0.15)
def twist_angle(a,b):
    # metric: vx, vy in m/s, wz scaled by 1 m lever
    na=np.linalg.norm(a,axis=1); nb=np.linalg.norm(b,axis=1); ok=(na>1e-3)&(nb>1e-3)
    c=np.sum(a*b,1)/np.maximum(na*nb,1e-9); return np.degrees(np.arccos(np.clip(c,-1,1))), ok
rawtg=np.concatenate([G['actions'][k,:len(P[k]),:3] for k in range(16)])
nearall=np.concatenate([G['phases'][k,:len(P[k]),0] for k in range(16)]).astype(bool)
cm_all=np.concatenate([P[k].corner_max.to_numpy() for k in range(16)])
base_r=realized(rawtg,1.0); intended=0.3*np.clip(rawtg,-1,1)
for s in [1.0,0.5,0.35,0.25]:
    r=realized(rawtg,s)
    ang_int,ok=twist_angle(r,intended)
    ang_cur,ok2=twist_angle(r,base_r)
    print(f's={s}: angle vs intended >10deg {np.mean(ang_int[ok]>10):.3f} | change vs current >10deg {np.mean(ang_cur[ok2]>10):.3f} | mean |cmd| {np.round(np.abs(r).mean(0),3)} | '
          f'near-goal(cm<0.15) mean|cmd| {np.round(np.abs(r[cm_all<0.15]).mean(0),3)} | frac any comp unsaturated {np.mean(np.any(np.abs(r)<0.149,1)):.2f}')
```