HYPOTHESIS: The target gripper's ramp is about 3x slower, which breaks the grasp in two ways. Slowly closing fingers read as nearly stopped, so the lift latch fires early. Brief negative gripper commands during closing also stall the slow fingers part-way, whereas in training the fast ramp let the fingers coast through such blips.

I freed the large stale globals and cached the observation, action and phase arrays, so repeated indexing no longer re-reads the .npz files. Now I rerun the closing-window a7 analysis. The window runs from close onset until the fingers reach 5 cm, for at most 25 steps.

I compare the fraction of steps with negative a7 in three cases: training (original weights), target (original) and target (Fix A). For the negative-after-positive blips under Fix A, I also attribute each to an input group by swapping in that group's values from the step before. If target blips are much more frequent than in training and Fix A removes only some, the stall mechanism needs separate treatment. The attributing group tells me whether an edit to that pathway is justified.

```python
def closing_window_states(O, vthr, maxlen=25):
    sel=[]
    for e in range(O.shape[0]):
        o=O[e]; w=o[:,60]-o[:,61]; v=o[:,62]-o[:,63]
        st=np.where((v<vthr)&(w>0.06))[0]
        if len(st)==0: continue
        t0=st[0]
        for t in range(t0, min(t0+maxlen,499)):
            if w[t]<0.05: break
            sel.append((e,t))
    return sel
str_=closing_window_states(TRO,-0.03); stg=closing_window_states(TGO,-0.01)
otr=TRO[tuple(np.array(str_).T)]; otg=TGO[tuple(np.array(stg).T)]
a7tr=acts(Wo,otr)[:,7]; a7g0=acts(Wo,otg)[:,7]; a7gA=acts(Wc,otg)[:,7]
print('closing-window states: train',len(otr),'target',len(otg))
print('frac a7<0  train orig %.3f | target orig %.3f | target FixA %.3f'%((a7tr<0).mean(),(a7g0<0).mean(),(a7gA<0).mean()))
print('mean a7     train orig %.2f | target orig %.2f | target FixA %.2f'%(a7tr.mean(),a7g0.mean(),a7gA.mean()))
ep=np.array([e for e,t in stg])
print('per-episode (seed, neg orig, neg A, window len):',[(int(seeds_tg[e]), int((a7g0[ep==e]<0).sum()), int((a7gA[ep==e]<0).sum()), int((ep==e).sum())) for e in np.unique(ep)])
neg=[i for i in range(1,len(stg)) if a7gA[i]<0 and stg[i-1][0]==stg[i][0] and a7gA[i-1]>0]
print('negative-after-positive events under A:',len(neg))
agg={g:[] for g in groups}
for i in neg:
    e,t=stg[i]; o=TGO[e]
    for g,idx in groups.items():
        oo=o[t].copy(); oo[idx]=o[t-1][idx]; agg[g].append(float(acts(Wc,oo[None])[0,7]-a7gA[i]))
print({g:round(float(np.mean(v)),2) for g,v in agg.items()})
```