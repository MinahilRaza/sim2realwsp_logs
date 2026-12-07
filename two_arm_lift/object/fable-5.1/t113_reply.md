HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The elbow variant (j1 −4.5, j3 −1.0) is also the cleaner translation: it pitches the hand only ~3°/step (vs ~6° for the current shoulder+wrist float), so the fingertips are less likely to dig into the loop top while lifting, and it moves toward the bar. Its remaining question is whether the lift is still decisive in the weak cases (where the policy already saturates the elbow at −1 and pushes down with the wrist). I will compute the quasi-static contact force (pinv(Jᵀ)·kp·0.05·a, as in run 93) for the net clipped command of each variant at all stall onsets: the float must turn the policy's downward 5–9 N push into a net upward force in every case, and I will compare the horizontal force direction (toward the bar vs inboard).

```python
def qs_force(o, r, d):
    q=o[19:26] if r==0 else o[69:76]; Bp,yw=BASE[r]; J=jac(q,Bp,yw)
    ao=policy_act(Worig,o[None])[0]; sl=slice(0,7) if r==0 else slice(8,15)
    a_=np.clip(ao[sl]+d,-1,1); tau=50.0*0.05*a_
    return handle_frame(o,r)@(np.linalg.pinv(J.T)@tau)
for r in (0,1):
    print(f'--- arm{r}: quasi-static force [inboard, along, up] N (policy own -> variants)')
    for nm,d in (('none',np.zeros(7)),('cur',dvec(j1=-4.5,j5=1.2) if r==0 else dvec(j1=-2.5,j5=0.8)),('j1only',dvec(j1=-4.5)),('j1j3',dvec(j1=-4.5,j3=-1.0)),('j1j3j5',dvec(j1=-4.5,j3=-1.0,j5=0.6)),('j1j3m07',dvec(j1=-4.5,j3=-0.7))):
        Fm=np.array([qs_force(o,r,d) for s,rr,o in stall_states if rr==r])
        print(f'  {nm:8s} med {np.round(np.median(Fm,0),1)}  up min {Fm[:,2].min():.1f}  n(up>0) {(Fm[:,2]>0).sum()}/{len(Fm)}  n(in<0 toward bar) {(Fm[:,0]<0).sum()}')
```