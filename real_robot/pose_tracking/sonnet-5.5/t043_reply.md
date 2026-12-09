HYPOTHESIS: The failure is a limit cycle driven by the policy's instantaneous velocity feedback meeting the real arm's extra lag; weakening or low-passing that pathway removes it, and the remaining failures come from the policy's static accuracy.

All four velocity edits hold up across added dead time, other trajectory durations and loop rates, noise, a different arm model and no hold gate. The one exception is plain x0.25 with a faster 0.12 s trajectory (48/100). Low-pass plus half gain was the steadiest, with 96/100 in every timing condition and 95th-percentile late speed at most 0.01 m/s. What is left is accuracy: friction-like play drops success to 80-90/100, and the recorded goals sit close to the 5 cm limit. I will check whether the static error shrinks for goals in general when the network reads the position error (err5) with a larger gain, on top of the low-pass edit, since a generic gain change would add margin without targeting particular goals.

```python
def edit_err(gamma, W):
    W={k:v.copy() for k,v in W.items()}
    W['W0'][:,cols_of('err')]*=gamma
    return W
Dw = C_['D lowpass6 + x0.5']
def static_eval(W, label):
    o3=simulate_tr(W); w=slice(350,400); d=o3['D'][w].mean(0); s=score_tr(o3)
    gid=tr['goal_id']
    # diverse goals only
    div=gid<0
    o=sim_tg2(W, init=init_tr, idx=np.arange(100)); s2=score_t(o); d2,v2=tg_metrics(o)
    o1=sim_tg2(W); s1=score_t(o1); d1,v1=tg_metrics(o1)
    print(f"{label:16s} TRAIN {s.sum():3d} d pct50/90/95 {np.round(np.percentile(d[div],[50,90,95]),3)} 4goals {np.round(d[gid>=0] if False else [d[i] for i in range(4)],3)} | TGdiv {s2.sum():3d} d {np.round(np.percentile(d2[div],[50,90,95]),3)} v95 {np.percentile(v2,95):.3f} | TG20 {s1.sum():2d} bygoal d {np.round([d1[tg['goal_id']==g].mean() for g in range(4)],3)}")
for g in [1.0,1.15,1.3,1.5,2.0]:
    static_eval(edit_err(g,Dw), f'D + err x{g}')
```