HYPOTHESIS: Lower gripper–handle friction in the target. The policy turns the lever through friction at the finger pads (fingers straddle it front/back), so in the target the hand slides instead of turning. A weaker squeeze and press (the policy's reaction to the slipping-state observations) leaves the handle stalled.

The target transition model (R² 0.38 for Δhandle) says the handle turns more when the policy presses harder downward (tangential force), pushes toward the pivot, keeps the fingers open around the lever and stays close to the door. Outward axial force drives the drift off the lever. In training, Δhandle barely depends on these forces, as expected when friction holds. Two physical compensations are therefore candidates: squeeze harder, or press harder/differently with the arm. Which gripper edit can work depends on how a7 drives the fingers. A direct position target (magnitude matters) and a sign-integrator (target += 0.01·sign(a7), as in some robosuite grippers) call for different edits. I'll fit both models to free-space finger dynamics and compare their fits.

```python
rowsD=[]
for e in range(100):
    T = first[e] if e<20 else 40
    g=O_tr[e,:,60]-O_tr[e,:,61]; gv=O_tr[e,:,62]-O_tr[e,:,63]; a=A_tr[e,:,7]
    c=np.zeros(500); cc=0.0
    for t in range(500): cc=np.clip(cc+0.01*np.sign(a[t]),-1,1); c[t]=cc
    c2=np.zeros(500); cc=0.0
    for t in range(500): cc=np.clip(cc+0.01*a[t],-1,1); c2[t]=cc
    for t in range(1,T-1):
        rowsD.append([g[t+1]-g[t], g[t], gv[t], a[t], np.sign(a[t]), c[t], c2[t], a[t-1]])
R=np.array(rowsD)
for cols,nm in [([1,2,3],'direct a7'),([1,2,4],'direct sign(a7)'),([1,2,5],'integrator sign'),([1,2,6],'integrator value'),([1,2,3,7],'direct a7 + lag')]:
    lr=LinearRegression().fit(R[:,cols],R[:,0]); print('%-18s R2 %.3f coef'%(nm,lr.score(R[:,cols],R[:,0])),lr.coef_.round(4),'icpt %.4f'%lr.intercept_)
```