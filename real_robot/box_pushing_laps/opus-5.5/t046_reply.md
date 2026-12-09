HYPOTHESIS: The ±0.15 per-axis clip inflates the policy's unsaturated base components relative to the saturated ones (mostly forward vx, about 2x), and the extra latency adds to it. The robot therefore drives into the box during strafing and sweeping, hits it with the hand and knocks it through the goal; Fix A restores the intended proportions.

Doubling the policy's velocity perception would push 14-18% of target vx/vy samples outside the training range (gait sway is amplified) and changes actions by only about 0.02, so I reject it and keep Fix A minimal. To link Fix A to the settle failures that cost the most laps, I'll look at every entry of the box into the goal region in both environments. For each entry I'll record the box speed, whether the 1 s hold followed, and, for target entries, the executed vs intended forward command in the preceding second, i.e. how much Fix A would reduce it. If failed target holds come with fast entries and inflated executed vx, Fix A acts directly on the settle failures. If entries are slow and the box is disturbed only afterwards, I'll look at what the policy does just after entering.

```python
def entries(at_goal, held_success_step):
    L,s,e=runs(at_goal); return s, L
rows=[]
for k in range(16):
    p=P[k]; n=len(p); ag=(p.corner_max.to_numpy()<0.08); t=p.t.to_numpy(); bs=box_speed(cols(p,'box_pos',3)[:,:2],t)
    yr=np.degrees(np.abs(yaw_rate(p.box_yaw.to_numpy(),t)))
    s,L=entries(ag,None); it=cols(p,'act_vel',3); ex=cols(C[k],'cmd_vel',3)
    for si,l in zip(s,L):
        if si<25: continue
        w=slice(si-50,si)
        rows.append(dict(env='target',k=k,held=l*0.02>=1.0,dur=l*0.02,bspd=np.nanmax(bs[si-10:si+1]),yr=np.nanmax(yr[si-10:si+1]),
                         vx_int=np.mean(it[w,0]),vx_exec=np.mean(ex[w,0]),vx_fixA=np.mean(0.5*it[w,0]),
                         rel_vx_exec=np.mean(np.abs(ex[w,0]))/max(np.mean(np.linalg.norm(ex[w],axis=1)),1e-6), rel_vx_int=np.mean(np.abs(it[w,0]))/max(np.mean(np.linalg.norm(it[w],axis=1)),1e-6)))
for e_ in range(100):
    n=int(T['length'][e_]); ce=T['corner_error'][e_,:n].max(1); ag=ce<0.08; t=np.arange(n)*0.02
    bs=box_speed(T['box_pose'][e_,:n,:2],t); yr=np.degrees(np.abs(yaw_rate(T['box_pose'][e_,:n,2],t)))
    s,L=entries(ag,None); it=T['vel_command'][e_,:n]
    for si,l in zip(s,L):
        if si<25: continue
        w=slice(si-50,si)
        rows.append(dict(env='train',k=e_,held=(l*0.02>=1.0) or (si+l>=n-1 and T['success'][e_]),dur=l*0.02,bspd=np.nanmax(bs[si-10:si+1]),yr=np.nanmax(yr[si-10:si+1]),
                         vx_int=np.mean(it[w,0]),rel_vx_int=np.mean(np.abs(it[w,0]))/max(np.mean(np.linalg.norm(it[w],axis=1)),1e-6)))
en=pd.DataFrame(rows)
print(en.groupby(['env','held']).agg(n=('k','size'),bspd=('bspd','median'),yr=('yr','median'),rel_vx_int=('rel_vx_int','median'),rel_vx_exec=('rel_vx_exec','median')).round(3))
print('entries per rollout: target', en[en.env=='target'].groupby('k').size().to_dict())
```