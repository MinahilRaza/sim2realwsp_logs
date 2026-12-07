HYPOTHESIS: The target gripper's command ramp is about 3x slower. In the original policy the slowly closing fingers read as stalled, so it lifts too early and misses the grasp. When grasps succeed, the longer closing lets the hand descend further and grip low. Low grips release late, and the 20-step opening delay then drops the carton past the compartment.

The helper functions are intact. intended() maps the arm actions through the FK Jacobian to an intended eef displacement per step. I will use it over the first finger-closing window of each episode. For train (original weights), target (original) and target (Fix A on the same recorded states), I will report the window length, the mean intended dz per step and the summed dz. If Fix A in the target gives about a training per-step descent over a 3x longer window, total descent grows about 3x and Fix A alone risks low grips. If the policy's descent is self-limiting (e.g. it stops once the hand nears the carton), Fix A is safe on this axis. Caveat: recorded states under Fix A would not actually occur in that order, so this is a per-state estimate, not a rollout.

```python
def closing_windows(O):
    wins=[]
    for e in range(O.shape[0]):
        w = O[e,:,60]-O[e,:,61]; v = O[e,:,62]-O[e,:,63]
        st = np.where((v<-0.01)&(w>0.045))[0]
        if len(st)==0: wins.append(None); continue
        t0=st[0]; t1=t0
        while t1<499 and (O[e,t1,62]-O[e,t1,63])<-0.005: t1+=1
        wins.append((t0,t1))
    return wins
def descent_table(O, W, wins):
    rows=[]
    for e,wn in enumerate(wins):
        if wn is None: continue
        t0,t1=wn
        o=O[e,t0:t1]; a=acts(W,o)
        q=o[:,14:21]; Jb=jac_batch(q.astype(np.float64))
        dz=np.einsum('nij,nj->ni',Jb,0.05*np.clip(a[:,:7],-1,1))[:,2]*1000
        actual = (O[e,t1,51]-O[e,t0,51])*1000
        rows.append((e,t0,t1-t0,round(float(dz.mean()),2),round(float(dz.sum()),1),round(float(actual),1)))
    return pd.DataFrame(rows,columns=['e','t0','len','dz_mean','dz_sum','actual_dz'])
W_A = Wc
wtr=closing_windows(tr['obs']); wtg=closing_windows(tg['obs'])
d_tr=descent_table(tr['obs'],Wo,wtr); d_tg0=descent_table(tg['obs'],Wo,wtg); d_tgA=descent_table(tg['obs'],W_A,wtg)
print('TRAIN orig', d_tr[['len','dz_mean','dz_sum','actual_dz']].describe().loc[['mean','50%','std']].round(2).to_string())
m=d_tg0.merge(d_tgA[['e','dz_mean','dz_sum']],on='e',suffixes=('_orig','_A'))
m['seed']=seeds_tg[m.e]
print(m.to_string())
```