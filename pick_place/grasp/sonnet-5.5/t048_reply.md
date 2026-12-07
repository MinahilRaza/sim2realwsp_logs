HYPOTHESIS: The target gripper closes about 2.5x more slowly (total finger speed ≈0.04 m/s vs ≈0.1–0.12 m/s in training). The policy's learned "wait while fingers are closing" brake reads finger velocity, so in the target it is only partly engaged and the arm lifts/carries before the grip is formed.

The velocity sweep confirms a graded, causal brake. With a closing speed of 0 the intended +y drive is 0.148 cm/step. At 0.048 m/s it falls to 0.088, and at 0.08–0.12 m/s it is close to 0 (0.03 / 0.002). The target's actual closing speed (median 0.037 m/s) therefore releases most of the brake. Replaying target seeds 0 and 10 with the finger-velocity inputs scaled ×2.5 cuts the premature carry drive during closing: at steps +8 to +10 of seed 0, +y drops from 0.25 to 0.06–0.14 cm/step, and in seed 10 the y drive goes slightly negative. This supports an input-rescaling edit on W0 columns 62–63. Before committing, I need to check two things. First, whether opening (release) is slowed by the same factor; if so, the rescaling is consistent for the whole gripper. Second, what went wrong in seeds 4 and 17, where the carton ended on the floor. I will trace those two episodes from grasp to the drop.

```python
def open_resp(d,e):
    a7=d['actions'][e,:,7]; g=d['obs'][e,:,60]-d['obs'][e,:,61]
    for t in range(60,480):
        if a7[t]<-0.5 and a7[t-1]>0 and (a7[t:t+8]<-0.3).all() and g[t]<0.06:
            return t, g[t:t+12]
    return None,None
for nm,d in [('TR',tr),('TG',tg)]:
    cnt=0
    for e in range(d['obs'].shape[0]):
        t,gs=open_resp(d,e)
        if t is not None and cnt<4: print(nm,e,'open at',t,' '.join(f"{x:.3f}" for x in gs)); cnt+=1
for s in [4,17]:
    i=int(np.where(tg['seed']==s)[0][0]); o=tg['obs'][i]; a=tg['actions'][i]; ph=tg['phases'][i]
    g=o[:,60]-o[:,61]; mp=o[:,7:10]; eef=o[:,49:52]
    print('=== seed',s)
    for t in range(150,290,6):
        print(f" t{t} gap{g[t]:.3f} a7{a[t,7]:+.1f} milk({mp[t,0]:+.3f},{mp[t,1]:+.3f},{mp[t,2]:.3f}) eef({eef[t,0]:+.3f},{eef[t,1]:+.3f},{eef[t,2]:.3f}) ph{ph[t].astype(int)}")
```