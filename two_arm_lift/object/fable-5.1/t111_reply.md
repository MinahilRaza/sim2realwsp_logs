HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The per-case view shows the weak-lift arm1 cases are those where the policy already saturates j3 at −1 (so the elbow term adds nothing) and pushes down with the wrist; in the cases where the policy has j3 = +1 the current float carries the hand 14–48 mm/step inboard while the elbow version cuts that to −8…+21. One thing the current design may have been chosen for is hand orientation: shoulder-back plus wrist-forward is roughly a pure translation, whereas shoulder-back plus elbow-flex could pitch the fingertips. I will quantify the change of the hand's approach axis (fingertip direction) per step for the three float variants at the stall states using the FK orientation, since a tilting hand could dig a fingertip into the loop top; then I will decide between the current direction and the elbow variant.

```python
def hand_axis_change(o, r, d):
    q=o[19:26].copy() if r==0 else o[69:76].copy(); Bp,yw=BASE[r]
    ao=policy_act(Worig,o[None])[0]; sl=slice(0,7) if r==0 else slice(8,15)
    a_on=np.clip(ao[sl]+d,-1,1); a_off=ao[sl]
    p0,R0_=fk(q,Bp,yw); res=[]
    for a_ in (a_off,a_on):
        p1,R1_=fk(q+0.05*a_,Bp,yw)
        # angle between hand z axes (approach direction) and pitch of the finger axis (y) relative to world z
        zz=np.degrees(np.arccos(np.clip(R0_[:,2]@R1_[:,2],-1,1)))
        res.append(zz)
    return res
for r in (0,1):
    for nm,d in (('cur',dvec(j1=-4.5,j5=1.2) if r==0 else dvec(j1=-2.5,j5=0.8)),('j1only',dvec(j1=-4.5)),('j1j3',dvec(j1=-4.5,j3=-1.0)),('j1j3j5',dvec(j1=-4.5,j3=-1.0,j5=0.6))):
        A_=np.array([hand_axis_change(o,r,d) for s,rr,o in stall_states if rr==r])
        print(f'arm{r} {nm:7s}: hand-approach-axis rotation per step (deg): policy-own med {np.median(A_[:,0]):.2f} max {A_[:,0].max():.2f} | with float med {np.median(A_[:,1]):.2f} max {A_[:,1].max():.2f}')
```