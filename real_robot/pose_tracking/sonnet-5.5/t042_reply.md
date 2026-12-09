HYPOTHESIS: The failure is a limit cycle driven by the policy's instantaneous velocity feedback meeting the real arm's extra lag; the cure is to weaken or low-pass that velocity pathway, not to predict ahead or change the action-history reading.

Two different families work equally well on both surrogates: scaling the velocity weights down (x0.1 to x0.25) and making the network read the mean velocity of the 6 history frames. Both reach 96/100 on diverse goals and 15/20 on target starts, with the training surrogate at 95/100. Velocity prediction, action-history averaging and removing only arm_qd or only tip_vel all fail. To choose between the working options I will stress them with more latency, slower trajectories, other loop rates, higher observation noise, the independent-joint arm model with and without friction play, and no hold gate. I will include the low-pass combined with half gain.

```python
C_ = {'A vel x0.0':edit_vel(0,0), 'B vel x0.25':edit_vel(0.25,0.25), 'C lowpass6':edit_vel_lowpass(), 'D lowpass6 + x0.5':edit_vel(0.5,0.5,edit_vel_lowpass())}
conds = [('nominal',{}),('dead +20ms',{'dead':0.038}),('dead +40ms',{'dead':0.058}),('dead +80ms',{'dead':0.098}),('dead -15ms',{'dead':0.003}),
         ('traj 0.28s',{'dur':0.28}),('traj 0.12s',{'dur':0.12}),('loop x1.2',{'dt_scale':1.2}),('loop x0.9',{'dt_scale':0.91}),('send every 8',{'send_every':8}),
         ('arm resid x1.5',{'gain_e':1.5}),('noise x5',{'noise':5.0}),('no hold gate',{'hold':False})]
def run_div(W, kw):
    o=sim_tg2(W, init=init_tr, idx=np.arange(100), **kw); s=score_t(o); d,v=tg_metrics(o); return s.sum(), np.median(v), np.percentile(v,95)
print(f"{'condition':18s} " + ' | '.join(f"{k:22s}" for k in C_))
for name,kw in conds:
    line=[]
    for k,W in C_.items():
        n,med,p95=run_div(W,kw); line.append(f"{n:3d}/100 v95 {p95:.3f}     ")
    print(f"{name:18s} "+' | '.join(line))
# independent-joint model, without and with friction-like play
for name,pj in [('indep model',PJ),('indep + play .006',PJ+np.array([0,0,0,0.006])),('indep + play .012',PJ+np.array([0,0,0,0.012])),('indep tau x4',PJ*np.array([1,4,1,1]))]:
    line=[]
    for k,W in C_.items():
        o=closed_tg_batch(W, np.arange(100), T=370, noise=0.3, init=init_tr, pj=pj); s=score_t(o); d,v=tg_metrics(o)
        line.append(f"{s.sum():3d}/100 v95 {np.percentile(v,95):.3f}     ")
    print(f"{name:18s} "+' | '.join(line))
```