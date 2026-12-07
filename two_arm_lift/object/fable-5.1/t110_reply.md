HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Adding an elbow term (j3 −1.0) to the shoulder lift turns the float's horizontal component from inboard (+3/+12 mm/step) to toward-the-bar (−6/−8), i.e. the same direction as the policy's own push and the training recoveries, while keeping a clear lift (+16/+15 median intended, ≈2 mm/step actual at the 0.14 response ratio, above the 0.6 mm/step gate-off threshold). The price is a smaller hop (min +11 arm0, but one arm1 case only +4.9). I will inspect the per-case numbers for arm1 to understand the weak case (which joints the policy saturates there), use j1 −4.5 for both arms (always saturates to −1), and also evaluate the candidate direction on the 41 training stall-onset states to make sure it behaves the same there.

```python
print('arm1 per-case: seed, policy a (j0..j6), cur -> [in,al,up], j1-4.5+j3-1.0 -> [in,al,up]')
for s,r,o in stall_states:
    if r!=1: continue
    ao=policy_act(Worig,o[None])[0][8:15]
    print(s, np.round(ao,2), np.round(net_motion(o,1,dvec(j1=-2.5,j5=0.8)),1), np.round(net_motion(o,1,dvec(j1=-4.5,j3=-1.0)),1), ' J j1/j3 up cols:', np.round(jcols_handle(o,1)[2,[1,3]],1), 'in cols', np.round(jcols_handle(o,1)[0,[1,3]],1))
# training stall onsets
tr_states=[]
for _,rw in dtr.iterrows():
    e=int(np.where(tr['seed']==rw.seed)[0][0]); tr_states.append((int(rw.seed),int(rw.arm),O_tr[e,int(rw.t0)]))
for r in (0,1):
    for nm,d in (('cur',dvec(j1=-4.5,j5=1.2) if r==0 else dvec(j1=-2.5,j5=0.8)),('j1j3',dvec(j1=-4.5,j3=-1.0))):
        M=np.array([net_motion(o,r,d) for s,rr,o in tr_states if rr==r]); Mo=np.array([net_motion(o,r,np.zeros(7)) for s,rr,o in tr_states if rr==r])
        print(f'TRAIN arm{r} {nm}: n={len(M)} med {np.round(np.median(M,0),1)} up min {M[:,2].min():.1f}  n(in<=0) {(M[:,0]<=0).sum()}  | policy own med {np.round(np.median(Mo,0),1)}')
```