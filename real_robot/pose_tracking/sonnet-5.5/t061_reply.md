HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining misses are static aiming errors with the body frozen (tip high with forward distance, slightly short at full reach).

A small forward stretch of the perceived goal (2% per metre beyond 0.8 m) brings goal 0 to 4.2 cm, lifts far goals to 65/100 and library goals to 94/96, with no harm to the new-goal sets. Error gains from 1.2 to 1.35 give nearly the same results, so 1.3 sits on a flat plateau below the 1.4 onset of gross failures. I will now assemble the full candidate (velocity low-pass over 6 frames at half gain, error gain 1.3, pitch-shaped aim correction, small reach stretch) and compare it with the dynamics-only fix through the whole stress suite. That covers extra delay up to 150 ms, loop-rate and trajectory changes, noise, friction, chained goals, gross failures and body clearance.

```python
def build_final(vel=0.5, gerr=1.3, k=0.025, kx=0.02, lp=True):
    W = edit_vel_lowpass() if lp else {n:v.copy() for n,v in W0orig.items()}
    W = edit_vel(vel,vel,W)
    W = edit_err(gerr,W)
    W = edit_pitchaim(W,k)
    W = edit_stretch(W,kx,0.8)
    return W
F = build_final()
cands={'D (dynamics only)':Dw,'F (full)':F}
conds2 = conds + [('dead +150ms',{'dead':0.168}),('dead+40 & traj .28',{'dead':0.058,'dur':0.28}),('traj .12 & dead -15',{'dur':0.12,'dead':0.003}),('arm resid x0',{'gain_e':0.0}),('seed 1 noise x2',{'seed':1,'noise':2.0}),('send phase 1',{'phase':1}),('send every 1',{'send_every':1})]
def suite(cands):
    print(f"{'condition (TG surrogate)':26s} " + ' | '.join(f"{k:52s}" for k in cands))
    for name,kw in conds2:
        line=[]
        for k,W in cands.items():
            o=sim_tg2(W, init=init_tr, idx=np.arange(100), **kw); s=score_t(o); d,v=tg_metrics(o)
            o4=sim_tg2(W, **kw); s4=score_t(o4); gid=tg['goal_id']
            line.append(f"lib {s.sum():3d} v95 {np.percentile(v,95):.3f} | TG20 {s4.sum():2d} {[int(s4[gid==g].sum()) for g in range(4)]}")
        print(f"{name:26s} "+' | '.join(f"{x:52s}" for x in line))
    for name,pj in [('indep model',PJ),('indep + play .006',PJ+np.array([0,0,0,0.006])),('indep + play .012',PJ+np.array([0,0,0,0.012]))]:
        line=[]
        for k,W in cands.items():
            o=closed_tg_batch(W, np.arange(100), T=370, noise=0.3, init=init_tr, pj=pj); s=score_t(o); d,v=tg_metrics(o)
            o4=closed_tg_batch(W, np.arange(20), T=370, noise=0.3, pj=pj); s4=score_t(o4); gid=tg['goal_id']
            line.append(f"lib {s.sum():3d} v95 {np.percentile(v,95):.3f} | TG20 {s4.sum():2d} {[int(s4[gid==g].sum()) for g in range(4)]}")
        print(f"{name:26s} "+' | '.join(f"{x:52s}" for x in line))
    for ed in [0,2,5,8]:
        line=[]
        for k,W in cands.items():
            o=simulate_tr(W, extra_delay=ed); s=score_tr(o); line.append(f"train surr {s.sum():3d} v95 {np.percentile(o['S'][350:400].mean(0),95):.3f}")
        print(f"{'train +%dms delay'%(ed*20):26s} "+' | '.join(f"{x:52s}" for x in line))
suite(cands)
```