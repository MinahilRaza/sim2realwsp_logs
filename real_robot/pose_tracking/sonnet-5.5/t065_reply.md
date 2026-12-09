HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The saved weights reproduce the candidate: 20/20 on the four goals, 98/100 on library goals, 150/150 on chained new goals in the target surrogate, and 98/100 in the training surrogate. Only 84 W0 columns and b0 changed (joint velocity, tip velocity, position error and goal-x inputs); action-history, joint-position and base inputs are untouched. The recorded episodes do not cover every starting condition, so I will test the saved policy from the robot's power-on reset pose with an empty action history, from random poses with large initial joint velocities, and with a goal switched mid-motion. I will also compare settling times and look for overshoot against the original policy's behaviour in training.

```python
def init_pose(qs, qds=None, goals=None):
    B=len(qs)
    qds = np.zeros((B,6)) if qds is None else qds
    return dict(q=qs.copy(), qd=qds.copy(), g=np.zeros(B), tgt=goals.copy(), ah=np.zeros((B,10,9)), des=qs.copy(), rq=qs.copy(), rv=qds.copy())
rng9=np.random.default_rng(9)
reset=np.array([0.0,-2.7,2.6,0.0,0.0,0.0])
G_mix=np.concatenate([four, Gn[:100]])
ini_reset=init_pose(np.tile(reset,(len(G_mix),1)), goals=G_mix)
q_rand=rng9.uniform([-1.8,-2.6,0.5,-1.0,-1.0,-1.5],[1.8,-0.8,2.6,1.0,1.0,1.5],size=(len(G_mix),6))
ini_fast=init_pose(q_rand, rng9.uniform(-0.8,0.8,(len(G_mix),6)), goals=G_mix)
def run_case(W, ini, env):
    if env=='tg': o=sim_tg2(W, init=ini, idx=np.arange(len(ini['q']))); s=score_t(o)
    else: o=simulate_tr(W, init=ini, idx=np.arange(len(ini['q']))); s=score_tr(o)
    st,vmax=transient(o); c,g=clearance(o['Q'])
    return o,s,st,vmax,c
for name,ini in [('from reset pose, empty history',ini_reset),('random pose + joint velocity',ini_fast)]:
    for lab,W,env in [('orig train-surr',W0orig,'trn'),('saved target-surr',cur,'tg'),('saved train-surr',cur,'trn')]:
        o,s,st,vmax,c=run_case(W,ini,env)
        print(f"{name:32s} {lab:18s} succ {s.sum():3d}/{len(G_mix)} four {s[:4].astype(int)} settle med {np.nanmedian(st):.2f}s p90 {np.nanpercentile(st,90):.2f}s  tip vmax med {np.median(vmax):.2f} deep(<-0.05) {(c<-0.05).sum()} gross {(o['D'][-30:].mean(0)>0.15).sum()}")
# goal switched mid-motion (at 0.6 s), then 8 s on the new goal
ini_a=init_pose(q_rand, goals=G_mix)
o,s,st,vmax,c=run_case(cur,ini_a,'tg'); k_sw=int(0.6/0.0219)
ini_b=dict(q=o['Q'][k_sw].copy(), qd=o['V'][k_sw].copy(), g=ini_a['g'], tgt=G_mix[rng9.permutation(len(G_mix))], ah=np.stack([o['A'][k_sw-9+m] for m in range(10)],1), des=o['Q'][k_sw].copy(), rq=o['Q'][k_sw].copy(), rv=o['V'][k_sw].copy())
for lab,W,env in [('orig train-surr',W0orig,'trn'),('saved target-surr',cur,'tg')]:
    o2,s2,st2,vmax2,c2=run_case(W,ini_b,env)
    print(f"goal switched mid-motion {lab:18s} succ {s2.sum()}/{len(G_mix)} settle med {np.nanmedian(st2):.2f}s deep {(c2<-0.05).sum()}")
# overshoot along approach: how often the distance rises by >5 cm after first getting within 8 cm
def overshoot(o):
    D=o['D']; B=D.shape[1]; n=0
    for b in range(B):
        idx=np.where(D[:,b]<0.08)[0]
        if len(idx): n+= D[idx[0]:,b].max()>0.13
    return n
o_o=simulate_tr(W0orig, init=ini_reset, idx=np.arange(len(G_mix))); o_s=sim_tg2(cur, init=ini_reset, idx=np.arange(len(G_mix)))
print('overshoot cases (re-leaves to >13 cm after reaching 8 cm): orig train', overshoot(o_o), 'saved target', overshoot(o_s))
```