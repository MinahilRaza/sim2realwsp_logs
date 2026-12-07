HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing lasts 14+ steps. The main grasp failure is the policy starting the +y/+z carry before contact, because its finger-velocity brake sees only a third of the trained signal. The brake, once restored, is a counter-push (−x/−y/−z) rather than a pure stop, so its strength must be judged by net hand drift.

The perturbation test shows the policy has almost no position feedback during closing: shifting the hand by 2 cm changes the intended motion by only 0.01–0.03 cm/step. Closing is therefore close to open-loop, and any constant drift accumulates over the longer target closing. Under E1 the target closing states get an extra (−0.055, −0.078, −0.034) cm/step. In training this cancels the carry drive after contact, but before contact it becomes a net −y/−x push. Arm momentum multiplies it by about 3, so it could move the hand about 3 cm sideways over 14 steps, as in the seed-3 tipping. To size the edit by physical outcome, I will compare predicted hand displacement from close command to contact. The reference is the training policy over its own closing windows; the target closing windows are evaluated under the original policy and under velocity-rescaling factors k = 1.5, 2, 2.5 and 3. All use the same fitted arm model run on recorded observations. The best k should bring both the +y/+z carry onset and the total drift down to training levels (about 1.6 cm actual).

```python
def window_disp(d,e,Wx,te_fixed=None):
    t0=first_close(d,e); o=d['obs'][e]; g=o[:,60]-o[:,61]; v=-(o[:,62]-o[:,63])
    if t0 is None or g[t0]<0.06: return None
    if te_fixed is None:
        te=t0+20
        for t in range(t0+2,t0+25):
            if v[t]<0.005 and g[t]<0.06: te=t;break
    else: te=t0+te_fixed
    n=te-t0
    return drift(Wx,o[t0:te+1],n=n+1)[-1]
trd=[window_disp(tr,e,W) for e in closeT]; trd=np.array([x for x in trd if x is not None])
print('TRAIN orig model-predicted disp t0->contact: mean',np.round(trd.mean(0),1),'|.| median',np.round(np.median(np.linalg.norm(trd,axis=1)),1),'n',len(trd))
cands={'orig':W}
for kk in [1.5,2.0,2.5,3.0]: cands[f'k{kk}']=make_E1(W,kk)
for nm,Wx in cands.items():
    D=[];names_=[]
    for i in range(20):
        r=window_disp(tg,i,Wx,te_fixed=14)
        if r is not None: D.append(r); names_.append(tg['seed'][i])
    D=np.array(D)
    print(f"TARGET {nm}: disp t0->t0+14 mean {np.round(D.mean(0),1)} |.| median {np.median(np.linalg.norm(D,axis=1)):.1f}  +y>2cm in {int((D[:,1]>2).sum())}/{len(D)}  |xy|>3cm in {int((np.linalg.norm(D[:,:2],axis=1)>3).sum())}")
```