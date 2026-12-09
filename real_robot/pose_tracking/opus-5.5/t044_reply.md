HYPOTHESIS: Two causes. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) Separately, in both environments the policy's residual hold error (~3 cm, which makes goals 2 and 3 marginal) seems to be left for the body commands to close. Those commands are never applied because the body is held fixed.

The hold-offset analysis supports the second point. Across 94 training successes the residual error is mainly vertical/lateral (radial only +1.1 cm on average). Its vertical component correlates strongly with the body commands at hold: pitch r = −0.81, height r = +0.71. Nothing else explains it as well. The policy commands e.g. a body height of a ≈ −0.18 (≈0.42 m in PPO's mapping) while the body stays at 0.52 m. So part of the arm's final correction is probably planned for a body pose that never happens. Next I will test this counterfactually. At training and target hold states I will overwrite the body entries of the action history with the values matching the actual fixed body (pitch 0, roll 0, height a = +1 ↔ 0.52 m). Then I will check whether the commanded fingertip (FK of θ_des) moves toward the goal, compared with leaving the history as recorded. A clear reduction of the commanded-tip-to-goal distance would support an edit that makes the body outputs report the fixed pose. No reduction, or an increase, would refute it.

```python
def cmd_dist_with_body(Wd, D, es, body_vals=None, rows=slice(350,400)):
    out=[]
    for e in es:
        L=int(D['length'][e]); 
        if isinstance(rows, slice): o=D['obs'][e,rows].copy()
        else: o=D['obs'][e,max(0,L-50):L].copy()
        if body_vals is not None:
            for i in range(10):
                s=F[f'act_hist{i}'].start; o[:,s+6:s+9]=body_vals
        g=o[:,F['hist5_target_b']]; p=commanded_tip(Wd,o)
        out.append(np.linalg.norm(p.mean(0)-g.mean(0)))
    return np.array(out)
succ=[e for e in range(100) if tr['success'][e]]
d_rec=cmd_dist_with_body(W_orig,tr,succ); d_nom=cmd_dist_with_body(W_orig,tr,succ,np.array([0,0,1.0])); d_zero=cmd_dist_with_body(W_orig,tr,succ,np.array([0,0,0.0]))
print('TRAIN successes: commanded tip-goal dist (cm) recorded body hist %.2f | body hist=(0,0,+1) %.2f | (0,0,0) %.2f'%(d_rec.mean()*100,d_nom.mean()*100,d_zero.mean()*100))
print('   frac improved with (0,0,1): %.2f; p90 change %.2f cm'%((d_nom<d_rec).mean(), np.percentile((d_nom-d_rec)*100,90)))
for gid in [1,2,3]:
    es=[e for e in range(20) if tg['goal_id'][e]==gid]
    a=cmd_dist_with_body(W_orig,tg,es,None,rows='last'); b=cmd_dist_with_body(W_orig,tg,es,np.array([0,0,1.0]),rows='last')
    print(f'TARGET goal {gid}: recorded {a.mean()*100:.2f} cm -> (0,0,1) {b.mean()*100:.2f} cm')
```