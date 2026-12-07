HYPOTHESIS: The target gripper's integrated command runs about 3x slower. The fingers open 16–22 steps after the open command instead of 4–7, and close late too. The policy's release timing is therefore about 13 steps late, so cartons drift past the compartment's -x edge. Separately, its finger-speed brake on carry onset is under-read.

Run 85 was invalid because of a bug in my simulation, not a finding. Even at c=0 (the unedited policy) it predicted openings 47–62 steps early, with "spurious" opens in 74 of 75 training episodes. The cause: I searched for the command dropping below the opening level u_c starting right after grasp onset. At that point the simulated integrator is still ramping up from fully open, so it is trivially below u_c.

The fix is to start the search only once the simulated command has actually closed (saturated at +1, or at least above u_c). With that, c=0 must reproduce the recorded finger-opening steps to within about 1–2 steps. That is the validity check I'll confirm before reading any of the c>0 results.

```python
def pred_open2(a7, g, tmax, s, uc):
    u = sim_u(a7, s)
    hi = np.where(u[g:tmax+1] >= 0.999)[0]
    if len(hi)==0: hi = np.where(u[g:tmax+1] >= uc)[0]
    if len(hi)==0: return tmax, False
    tcl = g + hi[0]
    k = np.where(u[tcl:tmax+1] < uc)[0]
    return (tcl + k[0] - 1, True) if len(k) else (tmax, False)
for c in [0, 0.5, 1.0, 1.5, 2.0]:
    for name,(d,eps,s,uc) in P.items():
        res=[]; spur=0
        for e in eps:
            o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
            if t0<0: continue
            tf_rec=finger_open_step(o,t0)
            if tf_rec<0: continue
            h1=H1[(name,e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7] - c*(h1[:,235]+0.99)
            g=d['phase_first_step'][e][1]
            tf,_=pred_open2(np.clip(z7,-1,1), g, tf_rec, s, uc)
            if c==0: tf0=tf
            if tf < d['phase_first_step'][e][3]: spur+=1   # finger opening before carry onset
            rel=min(tf+2,499); xy=o[rel,7:9]+LAND
            res.append((tf-tf_rec, xy))
        sh=np.array([r[0] for r in res]); XY=np.array([r[1] for r in res])
        print(f"c={c:.1f} {name:6s} n={len(res)} shift vs rec med {np.median(sh):+.0f} [{np.min(sh):+.0f},{np.max(sh):+.0f}] "
              f"land x med {np.median(XY[:,0]):+.3f} [{XY[:,0].min():+.3f},{XY[:,0].max():+.3f}] y med {np.median(XY[:,1]):+.3f} [{XY[:,1].min():+.3f},{XY[:,1].max():+.3f}] "
              f"in {sum(inside(x) for x in XY)} in2cm {sum(inside(x,0.02) for x in XY)} open<carry {spur}")
```