HYPOTHESIS: Lower friction between the fingers and the handle lever in the target. With the same commands as in training, the lever slides progressively out of the fingers during turning (fingers close from ~0.034 to ~0.01 m while the eef drifts axially off the lever by 3–5 cm). The handle stalls near 0.9–1.2 rad and the door is never pulled.

The paired time series show identical behaviour in both environments at first grasp: fingers pushed open to ~0.034–0.04 around the lever, same lever-frame position. Then the target loses grip progressively. In ep 2 the fingers go 0.034 → 0.026 → 0.022 → 0.018 → 0.0095 as the axial offset grows 2.1 → 4.8 cm. In training they stay at 0.03–0.04 with axial ~1–2 cm. That progressive sliding under unchanged commands is the signature of reduced friction rather than different geometry. Training also shows that friction anchoring hides how weakly the policy itself corrects the eef's position relative to the handle. To see what the network can do about it, I'll estimate the arm's local kinematic Jacobian from data, a regression of eef displacement on joint displacement in the contact region. With it I can translate the policy's joint actions into eef motion and measure how strongly the policy steers the eef back toward the handle when the handle is displaced.

```python
# local kinematic Jacobian from data: d eef = J dq, contact region
Xq=[];Ye=[]
for O in [O_tr,O_tg]:
    for e in range(O.shape[0]):
        d=np.linalg.norm(O[e,:-1,10:13],axis=1); m=(d<0.08)&(O[e,:-1,13]>0.0)
        dq=O[e,1:,14:21]-O[e,:-1,14:21]; de=O[e,1:,49:52]-O[e,:-1,49:52]
        Xq.append(np.c_[dq[m], O[e,:-1,14:21][m]]); Ye.append(de[m])
Xq=np.concatenate(Xq);Ye=np.concatenate(Ye)
# configuration-dependent J: regress de on dq and dq*q (bilinear)
q=Xq[:,7:]; dq=Xq[:,:7]; qc=q.mean(0)
F=np.c_[dq, (dq[:,:,None]*(q-qc)[:,None,:]).reshape(len(dq),-1)]
lrJ=LinearRegression(fit_intercept=False).fit(F,Ye)
print('n',len(F),'R2 bilinear %.4f'%lrJ.score(F,Ye), 'R2 linear %.4f'%LinearRegression(fit_intercept=False).fit(dq,Ye).score(dq,Ye))
J0=lrJ.coef_[:,:7]; print('J at mean config (eef xyz per rad of each joint):\n',J0.round(3))
def Jac(qv):
    B=lrJ.coef_[:,7:].reshape(3,7,7)
    return J0+np.einsum('aij,j->ai',B,qv-qc)
```