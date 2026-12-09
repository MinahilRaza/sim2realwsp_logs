HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the standing misses come from weak position-error feedback, but strengthening that also changes some approach paths.

The corner cut comes from the error gain, not from the velocity edit: error gain alone gives -4.3 and -4.9 cm, while low-pass alone leaves the original path. Goal 0 does have exact solutions within limits, but the policy settles about 0.5 rad away in the wrist and forearm joints, with the fingertip 6 cm off. That is a static aiming error of the policy, not a reach limit. Before trading accuracy against clearance I want proper numbers: count rollouts deeper than a given depth across all training starts and the 200 new goals, for gains 1.0, 1.15, 1.3 and 1.5, in both surrogates, next to success.

```python
def clear_stats(W):
    out={}
    for name,init,idx in (('tr100',init_tr,np.arange(100)),('new200',init_new,np.arange(200))):
        o=sim_tg2(W,init=init,idx=idx); o3=simulate_tr(W,init=init,idx=idx)
        for env,x,sc in (('tg',o,score_t(o)),('trn',o3,score_tr(o3))):
            c,_=clearance(x['Q'])
            out[(name,env)]=(c,sc)
    return out
CS={}
for g in [1.0,1.15,1.3,1.5]:
    CS[g]=clear_stats(edit_err(g,Dw))
CS['orig']=clear_stats(W0orig)
print('depth counts: n(clearance<-0.03), n(<-0.05); success; success with clearance>-0.035 (counted contact-free)')
for g,v in CS.items():
    line=[]
    for key,(c,sc) in v.items():
        line.append(f"{key[0]}/{key[1]}: {(c<-0.03).sum():2d},{(c<-0.05).sum():2d} succ {sc.sum():3d} safe-succ {(sc&(c>-0.035)).sum():3d}")
    print(g,' | '.join(line))
# which rollouts are deep for original (already risky paths)
c=CS['orig'][('tr100','trn')][0]; print('orig deep train rollouts', np.where(c<-0.03)[0], np.round(c[c<-0.03],3))
for g in [1.0,1.3]:
    c=CS[g][('tr100','trn')][0]; print(g,'deep train rollouts', np.where(c<-0.03)[0], np.round(c[c<-0.03],3))
# target chain: four goals visited in order, starting from the recorded first start
def run_chain(W, env, init_row=0, laps=2, base=None):
    base = init_tg if base is None else base
    cur={k:v[init_row:init_row+1].copy() for k,v in base.items()}
    goals=[tg['obs'][i,0,OBS_FIELDS['hist5_target_b']].astype(float) for i in range(4)]
    succ=[]; cl=[]; dist=[]
    for lap in range(laps):
        for gi,g in enumerate(goals):
            cur['tgt']=g[None]
            if env=='tg':
                o=sim_tg2(W, init=cur, idx=np.arange(1)); s=score_t(o)
            else:
                o=simulate_tr(W, init=cur, idx=np.arange(1)); s=score_tr(o)
            c,_=clearance(o['Q']); succ.append(bool(s[0])); cl.append(round(float(c[0]),3)); dist.append(round(float(o['D'][-30:,0].mean()),3))
            q=o['Q'][-1]; cur['q']=q.copy(); cur['qd']=o['V'][-1].copy(); cur['rq']=q.copy(); cur['rv']=np.zeros((1,6)); cur['des']=q.copy()
            cur['ah']=np.tile(o['A'][-1][:,None],(1,10,1))
    return succ, cl, dist
for lab,W in [('original',W0orig),('D',Dw),('D+err1.3',E13),('D+err1.5',E15)]:
    for env in ('tg','trn'):
        s,c,d=run_chain(W,env)
        print(f'{lab:10s} chain {env}: succ', s, '\n      min clear', min(c), 'late d', d)
```