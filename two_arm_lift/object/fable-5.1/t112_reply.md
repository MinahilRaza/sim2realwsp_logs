HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

`fk` needs the tool offset argument (0.095 m, as used by `jac`); I will pass it and rerun the hand-orientation comparison of the float variants.

```python
def hand_axis_change(o, r, d, tz=0.095):
    q=o[19:26].copy() if r==0 else o[69:76].copy(); Bp,yw=BASE[r]
    ao=policy_act(Worig,o[None])[0]; sl=slice(0,7) if r==0 else slice(8,15)
    a_on=np.clip(ao[sl]+d,-1,1); a_off=ao[sl]
    p0,R0_=fk(q,Bp,yw,tz); res=[]
    for a_ in (a_off,a_on):
        p1,R1_=fk(q+0.05*a_,Bp,yw,tz)
        res.append(np.degrees(np.arccos(np.clip(R0_[:,2]@R1_[:,2],-1,1))))
    return res
for r in (0,1):
    for nm,d in (('cur',dvec(j1=-4.5,j5=1.2) if r==0 else dvec(j1=-2.5,j5=0.8)),('j1only',dvec(j1=-4.5)),('j1j3',dvec(j1=-4.5,j3=-1.0)),('j1j3j5',dvec(j1=-4.5,j3=-1.0,j5=0.6))):
        A_=np.array([hand_axis_change(o,r,d) for s,rr,o in stall_states if rr==r])
        print(f'arm{r} {nm:7s}: approach-axis rotation per step (deg): policy-own med {np.median(A_[:,0]):.2f} max {A_[:,0].max():.2f} | with float med {np.median(A_[:,1]):.2f} max {A_[:,1].max():.2f}')
```