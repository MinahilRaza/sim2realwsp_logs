HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

On 100 initial states with the short carton, the model separates the candidates clearly. The original narrows to 30 mm while too shallow in 93% of approaches. C3 removes that but gives 77% palm first and 17% aborts. The two-condition interlock with a 35 mm width threshold gives 0% shallow, 79% in the good band, 19% palm first and 2% aborts, with the dive rate unchanged at 3.3 mm per step. A 36 mm threshold raises aborts to 8% for little gain, so I take 35 mm and d0 = 0.013.

Next I check the interlock per episode on the 20 recorded target approaches, using each episode's own recorded touch half-gap: the ten failures should move from 1.5 cm or shallower into the safe range, and the ten successes should stay there without aborting. I also run the tall training carton, to see whether the interlock disturbs the training environment. If any recorded success turns into an abort or a shallow touch, I will look at that case before saving.

```python
def per_episode_target(W,name,T=110):
    eps=list(range(20)); t0s=np.array([max(first_close_step(tg,e)-1,first_move(tg,e)-30,12) for e in eps])
    ro_=kin_rollout2(W,tg,eps,t0s,T=T); ob=ro_['obs']; top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    out=[]
    for i,e in enumerate(eps):
        o=tg['obs'][e].astype(np.float64); fm=first_move(tg,e); ft=0.5*(o[fm-1,60]-o[fm-1,61])*1000
        hit=np.where(f[i]<=ft+0.1)[0]
        if len(hit): k=int(hit[0]); dd=dep[i,k]; cls='shallow' if dd<1.75 else ('good' if dd<=3.3 else 'palm-first')
        else:
            kmax=int(np.argmax(dep[i])); dd=np.nan; k=np.nan; cls='abort' if dep[i,kmax:].min()<dep[i,kmax]-2.0 else 'approaching'
        sh=dep[i,:(int(k) if k==k else T)]<1.0
        out.append((cls,dd,(t0s[i]+k-fm) if k==k else np.nan,f[i,:(int(k) if k==k else T)][sh].min() if sh.any() else np.nan))
    return out
res_o=per_episode_target(Worig,'orig'); res_c=per_episode_target(Wc3,'C3'); WD=cand_D(0.013,0.035); res_d=per_episode_target(WD,'D')
rows=[]
for e in range(20):
    o=tg['obs'][e].astype(np.float64); fm=first_move(tg,e); top=Z_FLOOR+TOP_RATIO*(o[5,9]-Z_FLOOR)
    rows.append((int(tg['seed'][e]),bool(tg['success'][e]),round((top-o[fm-1,51])*100,2),round(0.5*(o[fm-1,60]-o[fm-1,61])*1000,1),
                 res_o[e][0],round(res_o[e][1],2),res_c[e][0],round(res_c[e][1],2),res_d[e][0],round(res_d[e][1],2),res_d[e][2],round(res_d[e][3],1)))
tabD=pd.DataFrame(rows,columns=['seed','succ','rec_touch_depth','rec_touch_halfgap','orig_model','orig_depth','C3_model','C3_depth','D_model','D_depth','D_touch_step_vs_rec','D_min_halfgap_shallow'])
pd.set_option('display.width',250); print(tabD.sort_values('succ').to_string())
for nm_c in ('orig_model','C3_model','D_model'):
    print(nm_c,'| failures:',tabD[~tabD.succ][nm_c].value_counts().to_dict(),'| successes:',tabD[tabD.succ][nm_c].value_counts().to_dict())
print('=== 100 TRAIN initial states, original tall carton (training environment; depth relative to the tall top) ===')
EV3[('tr','orig')]=eval_gate3(Worig,tr,None,'orig',back=18)[0]
EV3[('tr','D')]=eval_gate3(WD,tr,None,'D d0=.013 fs=35',back=18)[0]
```