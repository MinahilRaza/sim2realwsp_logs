HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The full candidate beats the dynamics-only fix in nearly every condition. In the target surrogate it reaches 98/100 on library goals and 20/20 on the four goals under nominal and most stressed settings. Its weak case is joint friction, where goal 0 (at full reach) is the first to fail. Before saving I will check chained new goals, gross failures and body clearance. I will also compare the reach stretch at 0.02 and 0.03, to see whether goal 0 gets more margin under friction without cost to library or near goals.

```python
def extra_checks(cands):
    for k,W in cands.items():
        line=f"{k:22s}"
        for env in ('tg','trn'):
            S,C,Dm=chain_eval(W,env,goals_seq,starts)
            line+=f" | {env} newchain {S.sum()}/150 safe {(S&(C>-0.035)).sum()} deep<-0.05 {(C<-0.05).sum()}"
        for name,(G,rows) in [('far100',(Gf,rf)),('new200',(Gn,start))]:
            ini=make_init(init_tr,G,rows); o=sim_tg2(W, init=ini, idx=np.arange(len(G))); s=score_t(o); c,_=clearance(o['Q']); d,v=tg_metrics(o)
            line+=f" | {name} tg {s.sum()} gross {(d>0.15).sum()} deep {(c<-0.05).sum()} safe-succ {(s&(c>-0.035)).sum()}"
        o=sim_tg2(W, init=init_tr, idx=np.arange(100)); c,_=clearance(o['Q']); s=score_t(o)
        line+=f" | lib safe-succ {(s&(c>-0.035)).sum()}"
        o4=closed_tg_batch(W, np.arange(4), T=370, noise=0.0, pj=PJ+np.array([0,0,0,0.006]))
        d4,_=tg_metrics(o4)
        o4b=closed_tg_batch(W, np.arange(4), T=370, noise=0.0, pj=PJ+np.array([0,0,0,0.012])); d4b,_=tg_metrics(o4b)
        o5=sim_tg2(W, idx=np.arange(4)); d5,_=tg_metrics(o5)
        line+=f"\n{'':22s}   goal-wise late d: nominal {np.round(d5,3)} play.006 {np.round(d4,3)} play.012 {np.round(d4b,3)}"
        print(line)
extra_checks({'orig':W0orig,'D':Dw,'F kx.02':F,'F kx.03':build_final(kx=0.03),'F k.03 kx.02':build_final(k=0.03)})
```