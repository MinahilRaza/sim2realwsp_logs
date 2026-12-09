HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity), which give too much high-frequency loop gain for the robot's `predict(0.2)` / 10 Hz SDK command path. It is further fed by the real gripper's rattle, which enters through the f1x-velocity input.

The strength scan gives a consistent dose response:

| Velocity scale | f1x qd read-out | Target loop eigenvalue | Training loop eigenvalue |
|---|---|---|---|
| 1.0 (original) | kept | 1.13 (unstable) | 0.86 |
| 0.8 | — | 0.92 | 0.69 |
| 0.7 | — | 0.81 | 0.60 |
| 0.6 | — | 0.71 | 0.52 |
| 0.5 | — | 0.60 | 0.43 |

The low-frequency band stays at ≈0.47 throughout. On the same recorded oscillating target inputs, the step-to-step action fluctuation falls to 0.42–0.64× at κ=0.6 with f1x qd removed. Removing f1x qd alone already cuts the sh0 fluctuation by 40% and the others by ~10%. The loop model treats the gripper as an external disturbance, so its eigenvalues do not depend on f1x. Next I will check the risk side, i.e. approach behaviour. On training and target approach states (0.05 < d < 0.3 m, moving), I will compute how far the edited policy's commanded fingertip (FK of θ_des) moves along the goal direction compared with the original. If the edit removes braking it would push the commanded tip past the goal and could overshoot. I will also update the notes.

```python
with open('/work/notes.md','a') as fh:
    fh.write("""
## Additional findings (runs 27-31)
- Training successes: last-1s mean d median 0.033, p95 0.046 -> once oscillation stops, hold accuracy OK.
- Goal 0: final actions identical in train/target (wr1 1.24 beyond clip, body pitch 1.6 saturated, el0 bent): fails because body is
  fixed (policy relies on body pitch), not because of target env. Shoulder-goal dist 0.968 m vs arm reach ~0.977 m.
- Real gripper f1x rattles: position jumps 5-12 mrad, qd spikes +-0.3-1 rad/s (train qd noise std 0.03). Sensitivity of wr1 action
  to f1x qd = 0.24/(rad/s). In target hold, action fluctuation contributions (wr1): arm_qd 0.086, tip_vel 0.072, act_hist 0.04,
  f1x_qd 0.032, arm_q 0.012, err 0.009.
- Strength scan (W0 cols scaled: arm qd & tip_vel by kv; f1x qd by kf):
  kv 1/.8/.7/.6/.5 -> loop TG 1.13/.92/.81/.71/.60, TR .86/.69/.60/.52/.43; low-band ~0.47 const.
  open-loop hold action-fluct ratio on recorded TG (kv .6,kf 0): 0.42-0.64.
""")
def tip_of_theta(theta6, f1x):
    return fk(np.r_[theta6, f1x])[0]
def approach_effect(Wd, D, es, Tlabel):
    proj=[]; lat=[]
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]; d,v=dist_speed(D,e)
        sel=np.where((d>0.05)&(d<0.3)&(v>0.2))[0]
        if len(sel)==0: continue
        a0=np.clip(policy_forward(W_orig,o[sel])[-1][:,:6],-1,1); a1=np.clip(policy_forward(Wd,o[sel])[-1][:,:6],-1,1)
        for n,i in enumerate(sel):
            f1x=o[i,F['hist5_arm_q_rel'].start+6]
            p0=tip_of_theta(center+a0[n]*half,f1x); p1=tip_of_theta(center+a1[n]*half,f1x)
            g=o[i,F['hist5_target_b']]; tip=g-o[i,F['hist5_err5']]/5; u=(g-tip)/np.linalg.norm(g-tip)
            proj.append(np.dot(p1-p0,u)); lat.append(np.linalg.norm((p1-p0)-np.dot(p1-p0,u)*u))
    proj=np.array(proj); lat=np.array(lat)
    print(f'{Tlabel}: n={len(proj)} commanded-tip shift along goal dir mean {proj.mean()*100:+.2f} cm (p10 {np.percentile(proj,10)*100:+.2f}, p90 {np.percentile(proj,90)*100:+.2f}); lateral mean {lat.mean()*100:.2f} cm')
for kv in [0.8,0.6,0.5]:
    Wd=make_edit(kv,0)
    approach_effect(Wd,tr,range(100),f'kv={kv} TRAIN'); approach_effect(Wd,tg,range(20),f'kv={kv} TARGET')
```