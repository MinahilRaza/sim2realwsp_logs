HYPOTHESIS: The 2-step action delay turns the policy's training-time period-2 dither into a slow arm wobble (period about 12 steps, mostly the wrist joints), and the policy's joint_vel → gripper pathway converts that wobble into runs of "open" commands that loosen the grip and drop the cube; together with the early, high grasp this explains the failures.

The attribution shows how the gripper is perturbed. During target holds, the slow fluctuations of a7 are carried mainly by the joint-velocity inputs (correlation 0.79 with a7, 27% of its variance), while in training a7's fluctuations come from the joint_acc readout of the period-2 dither (corr 0.57), which averages out. So the arm wobble is the root, and the velocity → a7 pathway is the conduit. To fix the root I need to know what sustains the wobble. The earlier per-state linear summary was ambiguous because it pooled real drift modes with oscillatory ones. I'll redo it, separating oscillatory modes (frequency 0.04-0.2 cycles/step) from drift: for each plant, compare their |λ|, and recompute with each input group removed. A clearly larger oscillatory |λ| for the target plant than for the training plant, which drops when one group is removed, would identify the pathway sustaining the wobble.

```python
def osc_mode(ev, lo=0.04, hi=0.2):
    fr=np.abs(np.angle(ev))/(2*np.pi); m=(fr>=lo)&(fr<=hi)
    if not m.any(): return 0.0, np.nan
    i=np.argmax(np.abs(ev)*m); return np.abs(ev[i]), fr[i]
rows=[]
idx=np.random.default_rng(2).choice(len(Shold_tg),60,replace=False)
for i in idx:
    o=Shold_tg[i]; Jg,Jv,Ja=jac_groups(Worig,o,'hold'); Jq=sum(Jg.values()); r={}
    for k,(kp,kd,c,d) in pl.items():
        m,f=osc_mode(np.linalg.eigvals(closed_loop(Jq,Jv,Ja,kp,kd,c,d))); r[k]=m; r[k+'_f']=f
    for nm,(a,b,cc) in {'no_pos':(Jq*0,Jv,Ja),'no_vel':(Jq,Jv*0,Ja),'no_acc':(Jq,Jv,Ja*0),'vel*0.5':(Jq,Jv*0.5,Ja),'pos*0.5':(Jq*0.5,Jv,Ja)}.items():
        m,f=osc_mode(np.linalg.eigvals(closed_loop(a,b,cc,25,10,1,2))); r['tg_'+nm]=m
    # wrist-only removal: zero rows for joints 4,6 of Jv
    Jv2=Jv.copy(); Jv2[[4,6]]=0; m,f=osc_mode(np.linalg.eigvals(closed_loop(Jq,Jv2,Ja,25,10,1,2))); r['tg_no_vel_wrist']=m
    rows.append(r)
D=pd.DataFrame(rows); print(D.median().round(3).to_string()); print('frac>1', (D[['train','target']]>1).mean().round(2).to_dict())
```