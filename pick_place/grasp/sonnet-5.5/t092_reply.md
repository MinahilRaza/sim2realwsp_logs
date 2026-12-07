HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6 to reach the carton, while the arm's closing behaviour, keyed to finger speed, is under-driven, so the hand moves (carries or descends) before two-pad contact and tips the carton.

Run 90 looked at the first 6 steps after the first close command, where seeds 0, 1, 3, 4, 5, 13, 17 and 18 start closing at the same step in both environments. Training shows a strong finger-axis motion and a world -y pull during closing, and the target original shows much less. E1 at k=2.5 restores the -y pull in the early-carry failures: seed 0 goes -0.37 → -1.90 against training's -0.56, seed 14 -0.93 → -1.89, seed 22 +0.49 → -1.68. But it overshoots in some successes (seeds 1, 11, 13: finger axis 3.5 against 0.6–2.0 in training), so the evidence for E1 is directional, not exact.

For the release side, there is a stronger robustness test than the 8 target carries. The integrator model fitted to the target gripper can be applied to the a7 sequences of all 75 training trajectories, which stand in for unseen target episodes. That predicts where each would land if the gripper were slow, under the original policy and under the unit-235 lead. I check the training-trajectory c=0 prediction against the observed target release-failure rate (2 of 8 carries).

The training-trajectory proxy is approximate after the training release step, because the arm motion afterwards was produced with the fingers already opening. So I also report how many predictions fall beyond that point.

I also confirm that E1-scaled target finger speeds stay within the range the network saw in training (no extrapolation).

```python
dT,epsT,sT,ucT=P['TARGET']
def proxy_target_release(c, eps=range(100)):
    out=[]
    for e in eps:
        o,a,ph=tr['obs'][e],tr['actions'][e],tr['phases'][e]; t0=open_cmd(o,a,ph)
        if t0<0: continue
        tf_rec=finger_open_step(o,t0)
        if tf_rec<0: continue
        h1=H1[('TRAIN',e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7]-c*(h1[:,235]+0.99)
        tf,ok=pred_open2(np.clip(z7,-1,1),tr['phase_first_step'][e][1],499,sT,ucT)
        xy=o[min(tf+2,499),7:9]+LANDE['TARGET']
        out.append((tf-tf_rec, xy, tf<tr['phase_first_step'][e][3]))
    return out
for c in [0,0.75,1.0,1.25,1.5]:
    r=proxy_target_release(c); XY=np.array([x[1] for x in r]); lag=np.array([x[0] for x in r])
    print(f"c={c:.2f} proxy(train traj, target gripper) n={len(r)} inside {sum(inside(x) for x in XY)} in2cm {sum(inside(x,0.02) for x in XY)} "
          f"x p10/50/90 {np.round(np.percentile(XY[:,0],[10,50,90]),3)} y p10 {np.percentile(XY[:,1],10):+.3f}  release-after-train-release med {np.median(lag):+.0f} (#>8: {(lag>8).sum()}) open<carry {sum(x[2] for x in r)}")
# finger speed ranges (normalized input) during closing
def qv_norm(o): return normalize(o)[...,62:64]
def closing_slice(d,e):
    tc=first_close(d,e); return slice(tc,tc+16) if tc>0 else None
Vtr=np.concatenate([qv_norm(tr['obs'][e][closing_slice(tr,e)]) for e in range(100) if closing_slice(tr,e)])
Vtg=np.concatenate([qv_norm(tg['obs'][e][closing_slice(tg,e)]) for e in range(20) if closing_slice(tg,e)])
mu=NORM['obs_mean'][62:64]; sd=np.sqrt(NORM['obs_var'][62:64]+NORM['epsilon'])
Vtg25=((tg['obs'][:,:,62:64]*2.5-mu)/sd)
Vtg25=np.concatenate([Vtg25[e][closing_slice(tg,e)] for e in range(20) if closing_slice(tg,e)])
for nm,V in [('train',Vtr),('target',Vtg),('target x2.5',Vtg25)]:
    print(nm,"norm qvel p1/p50/p99 f0",np.round(np.percentile(V[:,0],[1,50,99]),2),"f1",np.round(np.percentile(V[:,1],[1,50,99]),2), "clip",NORM['clip_obs'])
```