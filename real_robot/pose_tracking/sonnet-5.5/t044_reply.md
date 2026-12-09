HYPOTHESIS: The oscillation comes from the instantaneous velocity feedback meeting about 50 ms of extra lag; the separate static misses come from the policy correcting its position error too weakly with the body frozen.

Reading the position error with a larger gain shrinks the standing error across goals in general, not just on the recorded ones. The 95th percentile over diverse goals goes from 4.6 to 3.6-3.8 cm at x1.5, and goals 1-3 move well inside the 5 cm limit, with training success at 97. x2.0 breaks down, so there is a real stability limit, and x1.5 may be close to it under worse conditions. I will rerun the stress conditions for gains of 1.3 and 1.5 on top of the low-pass half-velocity edit, which also tells me how far below the unstable region each one sits.

```python
E13 = edit_err(1.3, Dw); E15 = edit_err(1.5, Dw)
def full_robust(cands):
    print(f"{'condition':20s} " + ' | '.join(f"{k:28s}" for k in cands))
    cl = conds + [('dead+40 & traj .28',{'dead':0.058,'dur':0.28}),('traj .12 & dead -15',{'dur':0.12,'dead':0.003}),('arm resid x0',{'gain_e':0.0})]
    for name,kw in cl:
        line=[]
        for k,W in cands.items():
            o=sim_tg2(W, init=init_tr, idx=np.arange(100), **kw); s=score_t(o); d,v=tg_metrics(o)
            line.append(f"{s.sum():3d} d95 {np.percentile(d,95):.3f} v95 {np.percentile(v,95):.3f}")
        print(f"{name:20s} "+' | '.join(f"{x:28s}" for x in line))
    for name,pj in [('indep model',PJ),('indep + play .006',PJ+np.array([0,0,0,0.006])),('indep + play .012',PJ+np.array([0,0,0,0.012]))]:
        line=[]
        for k,W in cands.items():
            o=closed_tg_batch(W, np.arange(100), T=370, noise=0.3, init=init_tr, pj=pj); s=score_t(o); d,v=tg_metrics(o)
            line.append(f"{s.sum():3d} d95 {np.percentile(d,95):.3f} v95 {np.percentile(v,95):.3f}")
        print(f"{name:20s} "+' | '.join(f"{x:28s}" for x in line))
    for ed in [2,5,8]:
        line=[]
        for k,W in cands.items():
            o=simulate_tr(W, extra_delay=ed); s=score_tr(o); line.append(f"{s.sum():3d} v95 {np.percentile(o['S'][350:400].mean(0),95):.3f}")
        print(f"{'train +%dms delay'%(ed*20):20s} "+' | '.join(f"{x:28s}" for x in line))
full_robust({'D':Dw,'D+err1.3':E13,'D+err1.5':E15})
```