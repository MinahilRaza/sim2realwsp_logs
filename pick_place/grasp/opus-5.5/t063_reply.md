HYPOTHESIS: The target gripper's ramp is about 3x slower, which causes two grasp failures. First, slowly closing fingers read as nearly stopped, so the arm lifts early. Second, and newly identified, any brief negative gripper command during closing immediately stalls the slow fingers part-way. In training the fast ramp's lead lets the fingers coast through such blips. A stalled finger pair then reads as "blocked", and the policy reopens.

Run 61's classification was confounded, and correcting it exposed this second mode. Many target "contact-first" attempts are not contacts. The fingers stopped at 6.0-7.5 cm (seeds 1, 2, 3, 6, 10, 14, 15, 21), well above the 4-5 cm contact width. These are stalls caused by a7 sign flips during closing. In run 50, seed 21's a7 alternated sign every other step, and seed 3's a7 dropped to -2.1 at a width of 5.9 cm.

I will quantify a7 sign behaviour within closing windows, from close onset until the fingers reach 5 cm or 25 steps pass. I compare training (original weights) with target (original and Fix A) using the fraction of steps with a7<0. I also run a group-swap attribution of the negative a7 steps under Fix A, using the preceding positive step. If the target has a much higher negative fraction than training and Fix A only partly lowers it, the stall is a separate env-driven mechanism. Its driving inputs then determine whether there is a justified pathway edit, such as strengthening the finger-motion-to-a7 commitment.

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
str_=closing_window_states(tr['obs'],-0.03); stg=closing_window_states(tg['obs'],-0.01)
otr=np.array([tr['obs'][e,t] for e,t in str_]); otg=np.array([tg['obs'][e,t] for e,t in stg])
a7tr=acts(Wo,otr)[:,7]; a7g0=acts(Wo,otg)[:,7]; a7gA=acts(Wc,otg)[:,7]
print('closing-window states: train',len(otr),'target',len(otg))
print('frac a7<0  train orig %.3f | target orig %.3f | target FixA %.3f'%((a7tr<0).mean(),(a7g0<0).mean(),(a7gA<0).mean()))
print('mean a7     train orig %.2f | target orig %.2f | target FixA %.2f'%(a7tr.mean(),a7g0.mean(),a7gA.mean()))
# recorded actions in train: how did negative blips affect finger motion next step?
print('per-episode count of negative a7 in target window (orig, A):')
ep=np.array([e for e,t in stg])
print([(int(seeds_tg[e]), int((a7g0[ep==e]<0).sum()), int((a7gA[ep==e]<0).sum()), int((ep==e).sum())) for e in np.unique(ep)])
# attribution of negative a7 under FixA vs the previous step
neg=[i for i in range(1,len(stg)) if a7gA[i]<0 and stg[i-1][0]==stg[i][0] and a7gA[i-1]>0]
print('negative-after-positive events under A:',len(neg))
agg={g:[] for g in groups}
for i in neg:
    e,t=stg[i]; o=tg['obs'][e]
    for g,idx in groups.items():
        oo=o[t].copy(); oo[idx]=o[t-1][idx]; agg[g].append(float(acts(Wc,oo[None])[0,7]-a7gA[i]))
print({g:round(float(np.mean(v)),2) for g,v in agg.items()})
```