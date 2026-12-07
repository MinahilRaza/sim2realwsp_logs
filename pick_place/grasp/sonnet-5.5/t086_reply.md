HYPOTHESIS: The target gripper's integrated command runs about 3x slower. The fingers start opening 16–22 steps after the open command instead of 4–7, and start closing late as well. On release, the policy keeps its training-time timing, so the carton is let go 10–15 steps too late along the -x sweep, and cartons opened late (seeds 4 and 17) fall outside. On closing, the finger-speed brake on carry onset is under-read.

Run 84: an integrator model fits the release timing well in both environments (mean error 1.1 steps in training, 1.5 in the target). Observed delays from the open command to finger motion are 4–7 steps in training and 16–22 in the target, so the target needs about 12–13 steps more. Carton height at the open command is the same in both (about 0.99 m), so height is not the trigger difference. Training opens close to the moment the carton enters the compartment (y≈0.035–0.1) and releases about 5 steps later at x≈0.03–0.08. Target releases come about 13 steps later, near the far -x edge.

The fix I'm testing is a gated release lead. It adds -c·(u235 + 0.99) to the a7 pre-activation. Unit 235 is the carton-y detector: about -0.99 over the start bin and during closing, +0.98 over the target bin. So the policy starts opening earlier as the carton approaches the compartment in y, which is the anticipation the slower gripper needs. Grasp and closing should be left almost untouched.

Only the a7 row changes, so arm actions are identical and the recorded trajectories stay valid up to the predicted earlier release. That makes the offline check exact apart from the integrator model. For c in {0, 0.5, 1, 1.5, 2}, I predict the release step and carton position in both environments, count releases inside the compartment with margin, and count spurious early opens. A good c should put target releases near the training release region (x≈0.03–0.06) with no spurious opens.

```python
P = {'TRAIN':(tr, range(100), 0.070, 0.55), 'TARGET':(tg, range(20), 0.045, 0.10)}
# landing offset calibration (train successes): final xy - xy when grasp lost
offs=[]
for e in range(100):
    o,a,ph=tr['obs'][e],tr['actions'][e],tr['phases'][e]; t0=open_cmd(o,a,ph)
    if t0<0 or not tr['success'][e]: continue
    r=np.where(~ph[t0:,1])[0]; r=t0+r[0]
    offs.append(o[-1,7:9]-o[r,7:9])
offs=np.array(offs); LAND=np.median(offs,0); print("landing offset train median",np.round(LAND,3),"iqr x",np.round(np.percentile(offs[:,0],[25,75]),3))
def inside(xy, m=0.0): return (-0.095+m<=xy[0]<=0.10-m) and (0.035+m<=xy[1]<=0.28-m)
H1 = {}
for name,(d,eps,s,uc) in P.items():
    for e in eps:
        _,_,_,_,h1,_ = policy_forward(W0o, d['obs'][e]); H1[(name,e)] = h1
for c in [0, 0.5, 1.0, 1.5, 2.0]:
    for name,(d,eps,s,uc) in P.items():
        res=[]; spur=0
        for e in eps:
            o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
            if t0<0: continue
            tf_rec=finger_open_step(o,t0); 
            if tf_rec<0: continue
            h1=H1[(name,e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7] - c*(h1[:,235]+0.99)
            a7=np.clip(z7,-1,1)
            u=sim_u(a7,s); g=d['phase_first_step'][e][1]
            k=np.where(u[g+2:tf_rec+1]<uc)[0]
            tf = g+1+k[0] if len(k) else tf_rec
            if tf < d['phase_first_step'][e][2]: spur+=1   # opens before lift
            rel = min(tf+2, 499)
            xy = o[rel,7:9] + LAND
            res.append((tf-tf_rec, xy, o[rel,8]))
        sh=np.array([r[0] for r in res]); XY=np.array([r[1] for r in res])
        print(f"c={c:.1f} {name:6s} n={len(res)} lead med {np.median(sh):+.0f} [{np.min(sh):+.0f},{np.max(sh):+.0f}] "
              f"land x med {np.median(XY[:,0]):+.3f} [{XY[:,0].min():+.3f},{XY[:,0].max():+.3f}] y med {np.median(XY[:,1]):+.3f} [{XY[:,1].min():+.3f},{XY[:,1].max():+.3f}] "
              f"inside {sum(inside(x) for x in XY)} inside(2cm) {sum(inside(x,0.02) for x in XY)} spur_before_lift {spur}")
```