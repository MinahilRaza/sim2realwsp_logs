HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is a tip-high bias that grows with reach, consistent with the arm counting on a body pitch that never happens.

Over about 540 goals the settled tip is typically 2.5 cm high, rising from 1.5 cm for near goals to 3.7 cm beyond 0.9 m reach. The recorded target rollouts show the same (4 cm high on the four goals), while the library goals show almost none, which is expected because they were pre-selected as goals this policy reaches. A bias that grows with distance in front of the body is what an unexecuted nose-down pitch would produce. So besides a constant lower aim, I will test an aim correction proportional to the goal's forward distance (the network reads the goal slightly pitched down), at a few strengths, and keep library goals as the do-no-harm check.

```python
def edit_pitchaim(W, k, c0=0.0):
    # network perceives goal z' = z - (c0 + k*x_goal) and err5_z' = err5_z - 5 (c0 + k*x_goal), in every history frame
    W={n:v.copy() for n,v in W.items()}
    W0=W['W0']
    for h_ in range(6):
        t_c=cols_of('tgt',[h_]); e_c=cols_of('err',[h_])
        zcol = k*(W0[:,t_c[2]] + 5*W0[:,e_c[2]])
        W0[:,t_c[0]] -= zcol
        W['b0'] = W['b0'] - c0*(W0[:,t_c[2]] + 5*W0[:,e_c[2]])
    return W
def aim_eval(W,label):
    out=f"{label:26s}"
    o1=simulate_tr(W, noise=0.0); d1=o1['D'][350:400].mean(0); lib=d1[tr['goal_id']<0]
    out+=f" lib {score_tr(o1)[tr['goal_id']<0].sum()}/96 med {np.median(lib):.3f} p95 {np.percentile(lib,95):.3f}"
    for name,(G,rows) in [('new200',(Gn,start)),('new150',allsets['new150']),('far100',(Gf,rf))]:
        ini=make_init(init_tr,G,rows); o=simulate_tr(W, init=ini, idx=np.arange(len(G)), noise=0.0); d=o['D'][350:400].mean(0)
        out+=f" | {name} {score_tr(o).sum()} med {np.median(d):.3f}"
        if name=='far100': out+=f" gross {(d>0.15).sum()}"
    o4=simulate_tr(W, init=init_tg, idx=np.arange(4), noise=0.0)
    out+=f" | 4g {np.round(o4['D'][350:400].mean(0),3)}"
    print(out)
aim_eval(Dg,'no aim shift')
aim_eval(edit_pitchaim(Dg,0.0,0.015),'const -1.5cm')
aim_eval(edit_pitchaim(Dg,0.0,0.02),'const -2cm')
for k in [0.02,0.025,0.03]:
    aim_eval(edit_pitchaim(Dg,k,0.0),f'-{k} * x_goal')
aim_eval(edit_pitchaim(Dg,0.015,0.005),'-(0.005 + 0.015 x)')
```