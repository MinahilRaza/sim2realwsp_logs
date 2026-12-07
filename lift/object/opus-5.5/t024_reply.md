HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, leaving the cube near or below the 0.84 m threshold. The fix is to add the missing anticipatory torque through the network's own grasp-mode unit 125.

Unit 125 is the network's "grasp mode" state, not a finger-position reader. Its value barely changes when the finger readings are swept from 0.08 to 0.02 (−0.98 approach / +0.97 carry). It turns on within 2-4 steps of the policy deciding to close and turns off again when the policy reopens for a regrasp (tg2 step 120, tg18 step 110, tr84 step 150). It also drops when the cube is far from the gripper (−0.65). So "+1 → carry the cube's weight, −1 → no load" is a clean trigger for weight anticipation. Before editing I need a robust estimate of the missing torque δa, so it is not an artefact of one model fit. Next I will re-estimate δa with three dynamics-model variants: free+carry, carry-only, and a diagonal-velocity model. I will compute per-episode estimates for the 19 target carries plus a bootstrap over episodes, and project each onto the eef-z Jacobian. If all variants agree on joints 1/3/5 (≈ −0.09, +0.05, +0.05) and give lift ≈ 0.07 with a small spread across episodes, the load is a stable physical quantity I can build into the weights.

```python
def fit_model(Xs,Ys): 
    C,*_=np.linalg.lstsq(Xs,Ys,rcond=None); return C
Xa_t,Ya_t,Ea_t=jd(tr,100,'air'); Xf_t,Yf_t,_=jd(tr,100,'free'); Xa_g,Ya_g,Ea_g=jd(tg,20,'air')
variants={'free+carry':fit_model(np.r_[Xa_t,Xf_t],np.r_[Ya_t,Yf_t]),'carry_only':fit_model(Xa_t,Ya_t)}
# diagonal-velocity variant: a (7) full, qd diagonal only
def fit_diag(X,Y):
    C=np.zeros((15,7))
    for j in range(7):
        Z=np.c_[X[:,:7],X[:,7+j],X[:,14]]; c,*_=np.linalg.lstsq(Z,Y[:,j],rcond=None)
        C[:7,j]=c[:7]; C[7+j,j]=c[7]; C[14,j]=c[8]
    return C
variants['diag_vel']=fit_diag(np.r_[Xa_t,Xf_t],np.r_[Ya_t,Yf_t])
for nm,C in variants.items():
    A=C[:7].T; r=(Ya_g-Xa_g@C).mean(0); da=np.linalg.solve(A,-r)
    rt=(Ya_t-Xa_t@C).mean(0); dat=np.linalg.solve(A,-rt)
    print(f'{nm:11s} target da={da.round(3)} lift={Jz@da:.4f} | train-carry da={dat.round(3)}')
C=variants['free+carry']; A=C[:7].T
per=[]
for e in np.unique(Ea_g):
    mm=Ea_g==e; r=(Ya_g[mm]-Xa_g[mm]@C).mean(0); per.append(np.linalg.solve(A,-r))
per=np.array(per); print('per-episode da mean',per.mean(0).round(3),'sd',per.std(0).round(3)); print('per-ep lift',(per@Jz).round(3))
rng=np.random.default_rng(1); eps=np.unique(Ea_g); bs=[]
for b in range(200):
    sel=rng.choice(eps,len(eps)); idx=np.concatenate([np.where(Ea_g==e)[0] for e in sel])
    r=(Ya_g[idx]-Xa_g[idx]@C).mean(0); bs.append(np.linalg.solve(A,-r))
bs=np.array(bs); print('bootstrap da 2.5/97.5%:',np.percentile(bs,2.5,0).round(3),np.percentile(bs,97.5,0).round(3))
```