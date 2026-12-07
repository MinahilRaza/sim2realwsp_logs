HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); the policy's learned velocity damping is too weak for this arm, so robot0 overshoots, knocks/tilts the pot and cannot hold its handle.

The edit is saved and reproduces exactly. Now I check robustness and that the cause explains all ten target failures: for every target episode I compare with its matched training episode the peak robot0 joint speed and the pot displacement/tilt before any grasp (evidence of robot0 hitting the pot), and relate failure to the initial pot yaw to see whether failures cluster in particular initial states. I also quantify, per task phase (approach, grasp, lift, hold), how much the edited policy's robot0 actions change on training and target states — the damping should act mostly in the fast approach/overshoot phases and be negligible while holding, which is what keeps the training-environment behaviour intact.

```python
def yaw_deg(q):
    x,y,z,w = q; return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
print("ep tgtSucc | yaw0 | peak|v0| tr/tg (first 60) | pot disp before first grasp tr/tg (cm) | max tilt before first grasp tr/tg | d0 overshoot (max d0 after first <5cm) tg")
for i in range(20):
    rows=[]
    for d in [tr,tg]:
        o=d['obs'][i]; ph=d['phases'][i]
        g = np.where(ph[:,2]|ph[:,3])[0]; tg_ = g[0] if len(g) else 500
        disp = np.linalg.norm(o[:tg_,0:2]-o[0,0:2],axis=1).max()*100
        tilt = tilt_deg(o[:tg_,3:7]).max()
        pv = np.abs(o[:60,40:47]).max()
        d0 = np.linalg.norm(o[:,13:16],axis=1); r = np.where(d0<0.05)[0]; over = d0[r[0]:r[0]+40].max() if len(r) else np.nan
        rows.append((pv,disp,tilt,over))
    print(f"{i:2d} {int(tg['success'][i])} | {yaw_deg(tr['obs'][i,0,3:7]):6.1f} | {rows[0][0]:.2f}/{rows[1][0]:.2f} | {rows[0][1]:.1f}/{rows[1][1]:.1f} | {rows[0][2]:.1f}/{rows[1][2]:.1f} | {rows[1][3]:.3f}")
# per-phase action change of edited policy
def phase_of(ph):
    out = np.zeros(ph.shape[0],dtype=int)  # 0 approach,1 grasping(any grasp, no lift),2 lift(not success),3 hold(success)
    out[(ph[:,2]|ph[:,3])&~ph[:,4]] = 1; out[ph[:,4]&~ph[:,5]] = 2; out[ph[:,5]] = 3; return out
for name,d in [('train',tr),('target',tg)]:
    X = normalize(d['obs'].reshape(-1,119)); P = np.concatenate([phase_of(d['phases'][i]) for i in range(d['obs'].shape[0])])
    da = actions_from(Wcur,X)-actions_from(W,X)
    for p,pn_ in enumerate(['approach','grasping','lifting','holding']):
        sel=P==p; print(f"{name} {pn_:9s} n={sel.sum():6d} mean|da| robot0 joints {np.abs(da[sel,:7]).mean():.3f}  grip0 {np.abs(da[sel,7]).mean():.3f}  robot1 {np.abs(da[sel,8:16]).mean():.3f}  mean|v0| {np.abs(d['obs'].reshape(-1,119)[sel,40:47]).mean():.3f}")
```