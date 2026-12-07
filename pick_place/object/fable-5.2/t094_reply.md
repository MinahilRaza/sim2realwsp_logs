HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The two-condition interlock behaves as intended in the model. With a 35 mm safe half-gap it keeps the original dive rate (3.1–3.3 mm per step) and almost never fails to reach the carton (0–2% against 10–15% for C3), and it produces no shallow closures at 27 mm or 21 mm. With 37 mm the fingers are again held nearly static and the "never" share returns to 10–13%, so the width threshold must leave room for the policy's dither.

Two questions remain before choosing parameters. First, with 35 mm the dither dips to 32.8 mm above the top, so I need the shallow-touch share at slightly narrower gaps (31 and 29 mm) and an intermediate 36 mm setting. Second, half or more of the 27 mm closures land past 3.3 cm in the free-space model, meaning the palm would reach the carton top a step or two before the fingers. I will check in both environments' recordings whether that already occurs and how those episodes ended: cases where the site reached about 3 cm below the top while the fingers were still clearly wider than the eventual grasp. If such palm-first cases mostly succeed, I will favour the deeper release; if they fail, the shallower one.

```python
# ---- recorded evidence on "palm first": site reaches >=3.0 cm below top while fingers still wide ----
def palm_cases(d,name):
    rows=[]
    for e in range(d['obs'].shape[0]):
        o=d['obs'][e].astype(np.float64); fm=first_move(d,e); top=0.8+TOP_RATIO*(o[5,9]-0.8)
        dep=(top-o[:,51])*100; f=0.5*(o[:,60]-o[:,61])*1000
        g=d['phases'][e][:,1]; g1=int(np.argmax(g)) if g.any() else -1
        w=np.arange(max(fm-15,0),min(fm+12,500))
        kdeep=[t for t in w if dep[t]>=3.0]
        if not kdeep: continue
        t3=kdeep[0]; fg=f_lift(d,e)
        rows.append((e,bool(d['success'][e]),fm,t3-fm,dep[fm-1],f[t3],fg,f[t3]-fg if np.isfinite(fg) else np.nan,g1-t3 if g1>=0 else np.nan,dep[w].max()))
    df_=pd.DataFrame(rows,columns=['ep','succ','fm','t_depth3_minus_fm','depth_at_fm','f_at_depth3','f_grasp','f_excess_at_depth3','steps_depth3_to_grasp','max_depth'])
    print(name,'episodes reaching depth>=3.0 cm near first touch:',len(df_),'of',d['obs'].shape[0],'| success among them %.2f (overall %.2f)'%(df_.succ.mean(),d['success'].mean()))
    wide=df_[df_.f_excess_at_depth3>3.0]
    print('   of these, fingers still >3 mm wider than the eventual grasp at depth 3.0: n=%d, success %.2f | steps from depth 3.0 to both-pad grasp: med %.1f max %.0f'%(len(wide),wide.succ.mean() if len(wide) else np.nan,wide.steps_depth3_to_grasp.median() if len(wide) else np.nan,wide.steps_depth3_to_grasp.max() if len(wide) else np.nan))
    early=df_[df_.t_depth3_minus_fm<0]
    print('   depth 3.0 reached BEFORE the carton first moved: n=%d, success %.2f'%(len(early),early.succ.mean() if len(early) else np.nan))
    return df_
pc_tr=palm_cases(tr,'TRAIN '); pc_tg=palm_cases(tg,'TARGET')
print(pc_tr[pc_tr.f_excess_at_depth3>3.0].round(2).head(25).to_string())
print(pc_tg.round(2).to_string())
# success vs touch depth in train (depth below the tall top at first move)
dtr_=np.array([(0.8+TOP_RATIO*(tr['obs'][e][5,9]-0.8)-tr['obs'][e][first_move(tr,e)-1,51])*100 for e in range(100)])
for lo_,hi_ in ((-9,1.0),(1.0,1.75),(1.75,2.5),(2.5,3.0),(3.0,9)):
    m_=(dtr_>=lo_)&(dtr_<hi_); print('train first-touch depth %.2f..%.2f: n=%d success %.2f'%(lo_,hi_,m_.sum(),tr['success'][m_].mean() if m_.sum() else np.nan))
# ---- finer comparison of interlock settings ----
variants3={'D d0=.013 fs=35':cand_D(0.013,0.035),'D d0=.016 fs=35':cand_D(0.016,0.035),'D d0=.013 fs=36':cand_D(0.013,0.036),'D d0=.016 fs=36':cand_D(0.016,0.036)}
for nm_v,Wv in variants3.items():
    EV2[('tg',nm_v)]=eval_gate2(Wv,tg,None,'TG  '+nm_v,fts=(31,29,25))
    EV2[('trs',nm_v)]=eval_gate2(Wv,tr,MZ_T,'TRs '+nm_v,back=18,fts=(31,29,25))
```