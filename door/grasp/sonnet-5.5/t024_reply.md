HYPOTHESIS: the stalls are decided at first contact, within about 20 steps after reach (the hand is deflected 3 cm in y instead of 1.5 cm, with the same reach time and the same offsets at first reach), and their rate is the same in both environments (6/100 in training, 2/20 in the target). So they are an intrinsic policy weakness, not a target effect. The target-specific effect is the weaker grasp, which lowers the final hinge in the marginal slow-opening episodes (ep 1: 0.271).

I'll look at the end-state equilibrium that sets the final hinge. In episodes where the door ends below the 0.4 limit, the pull force and the lever return are in balance. I'll check, across all training and target episodes, how the final hinge (mean of the last 50 steps) relates to the late arm action magnitude, the lever spring-back and the finger state. The question is whether more pull force in that phase would raise the final hinge, i.e. whether the margin is limited by the policy's own gain.

```python
def end_feats(O,A,eps):
    rows=[]
    for i in eps:
        s=slice(450,500)
        rows.append((i,O[i,s,hg].mean(),O[i,s,hq].mean(),O[i,s,60].mean(),O[i,s,61].mean(),np.linalg.norm(A[i,s,:7],axis=1).mean(),A[i,s,7].mean(),
                     np.linalg.norm(O[i,s,10:13],axis=1).mean(), O[i,s,11].mean(), O[i,s,12].mean()))
    return pd.DataFrame(rows,columns=['ep','hinge','handle','q1','q2','|a|','a7','d','h2e_y','h2e_z'])
E_tr=end_feats(O_tr,A_tr,range(100)); E_tg=end_feats(O_tg,A_tg,range(20))
E_tr['env']='tr'; E_tg['env']='tg'
E=pd.concat([E_tr,E_tg]); E=E[E.hinge>0.2]   # opened episodes
print("opened eps:",len(E_tr[E_tr.hinge>0.2]),len(E_tg[E_tg.hinge>0.2]))
print(E.groupby('env')[['hinge','handle','q1','q2','|a|','a7','d','h2e_y','h2e_z']].mean().round(3))
print("fraction final hinge<0.395:", E.groupby('env').apply(lambda d:(d.hinge<0.395).mean()).round(3).to_dict())
print("corr with final hinge (all opened):"); print(E[['hinge','handle','q1','q2','|a|','a7','d','h2e_y','h2e_z']].corr()['hinge'].round(2).to_dict())
low=E[E.hinge<0.39].sort_values('hinge'); print(low.round(3).head(20).to_string())
# for those below limit: is hinge still creeping up? slope over last 100 steps
def slope_end(O,i): 
    h=O[i,400:,hg]; return np.polyfit(np.arange(len(h)),h,1)[0]*100
print("creep per 100 steps, low eps:", [(int(r.ep),r.env,round(slope_end(O_tr if r.env=='tr' else O_tg,int(r.ep)),4)) for r in low.itertuples()][:12])
```