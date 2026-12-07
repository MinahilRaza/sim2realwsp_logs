HYPOTHESIS: unknown

The target success rate is 0.70 (14/20) versus 0.94 in training. Several target episodes still succeed, but some take longer: returns of 232, 210 and 188 suggest late opening. Failures have returns around 70, so the door is never opened and little handle-turn reward is collected. Next I'll compare matched episodes over time: the first step where the handle turns, the first door-open step, the maximum handle angle, the maximum hinge angle and the minimum handle distance. Then I'll check whether initial observations (door pose, handle pose, joints) are identical between matched episodes. If the initial observations are identical and only the later trajectories diverge, the change is in dynamics (for example a stiffer latch or door, or friction), not geometry.

```python
def summ(d, i):
    o = d['obs'][i]
    hq = o[:,13]; hg = o[:,6]; dist = np.linalg.norm(o[:,10:13],axis=1)
    t_turn = np.argmax(np.abs(hq)>0.3) if (np.abs(hq)>0.3).any() else -1
    t_open = np.argmax(d['is_success'][i]) if d['is_success'][i].any() else -1
    return dict(ret=d['episode_return'][i].round(1), succ=int(d['success'][i]), dmin=dist.min().round(3), t_reach=int(np.argmax(dist<0.03)) if (dist<0.03).any() else -1,
                hq_max=np.abs(hq).max().round(2), t_turn=t_turn, hg_max=hg.max().round(3), hg_end=hg[-1].round(3), t_open=t_open)
rows=[]
for i in range(20):
    a=summ(tr,i); b=summ(tg,i)
    rows.append({**{'tr_'+k:v for k,v in a.items()}, **{'tg_'+k:v for k,v in b.items()}})
df=pd.DataFrame(rows); print(df.to_string())
# initial obs differences
d0 = tg['obs'][:,0,:]-tr['obs'][:20,0,:]
print('max abs initial obs diff per field:')
for k,s in OBS_FIELDS.items(): print(k, np.abs(d0[:,s]).max().round(5))
```