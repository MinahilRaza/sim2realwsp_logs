HYPOTHESIS: The policy's lateral gain is too low for the reduced clearance in the target. Reading g2c y at m times its value should raise the commanded y correction by about m and delay descent until the hand is aligned.

I now run the counterfactual on the current edit (E1+E2). I scale the W0 column for g2c y (obs 8), shifting b0 so it is an exact input scaling about the normaliser mean. I map action changes to eef velocity with a local linear map fitted on free-motion data. I report three things per m. The first is the slope of the commanded y velocity against g2c y in the approach. The second is the change in a_grip, in the approach, at the closing moment and in the hold. The third is the change in the hold phase actions, which E2 relies on.

```python
Wc = current_weights()
def scaled_W(W, j, m):
    W2_ = {k:v.copy() for k,v in W.items()}
    s = np.sqrt(NORM['obs_var'][j]+NORM['epsilon']); mu_j = NORM['obs_mean'][j]
    W2_['W0'][:,j] = m*W['W0'][:,j]
    W2_['b0'] = W['b0'] + W['W0'][:,j]*(m-1)*mu_j/s
    return W2_
# local linear map action->eef displacement from free motion (approach, gripper open)
Oall = np.concatenate([Otr, Otg]); Aall = np.concatenate([Atr, Atg])
v = Oall[:,1:,45:48]-Oall[:,:-1,45:48]
sel = np.zeros(v.shape[:2],bool); sel[:,5:70]=True; sel &= (Aall[:,:-1,7]<0)
Xa = np.c_[Aall[:,:-1,:7][sel], np.ones(sel.sum())]
Jfit = np.linalg.lstsq(Xa, v[sel], rcond=None)[0]   # (8,3)
J = Jfit[:7].T  # (3,7)
pred = Xa@Jfit; print('R2 per axis', [1-((v[sel][:,k]-pred[:,k])**2).sum()/((v[sel][:,k]-v[sel][:,k].mean())**2).sum() for k in range(3)])
print('J (m per unit action)\n', np.round(J,4))

def acts(W, O): 
    return policy_act(W, O.reshape(-1,60)).reshape(O.shape[:-1]+(8,))
A0_tg = acts(Wc, Otg); A0_tr = acts(Wc, Otr)
print('sanity: edited vs recorded actions (target) mean abs diff', np.abs(A0_tg-Atg).mean(), ' train', np.abs(A0_tr-Atr).mean())
res={}
for m in (1.0,1.5,2.0,3.0):
    Wm = scaled_W(Wc, 8, m)
    for nm,O,A0 in (('train',Otr,A0_tr),('target',Otg,A0_tg)):
        Am = acts(Wm, O)
        dA = Am-A0
        dv = np.einsum('ij,etj->eti', J, dA[...,:7])
        out=[]
        # approach phase mask: t<90 & original a_grip<0.
        ap = np.zeros(A0.shape[:2],bool); ap[:,5:90]=True; ap &= (A0[...,7]<0)
        gy = O[...,8]
        slope = np.polyfit(gy[ap], (np.einsum('ij,etj->eti',J,Am[...,:7]))[...,1][ap],1)[0]
        slope0 = np.polyfit(gy[ap], (np.einsum('ij,etj->eti',J,A0[...,:7]))[...,1][ap],1)[0]
        hold = np.zeros(A0.shape[:2],bool); hold[:,150:]=True
        print(f'm={m} {nm}: vy-vs-gy slope {slope0:.4f}->{slope:.4f}; mean dA_grip approach {dA[...,7][ap].mean():+.3f}, max|dA_grip| approach {np.abs(dA[...,7][ap]).max():.2f}, '
              f'hold mean|dA_joint| {np.abs(dA[...,:7][hold]).mean():.4f}, hold mean dA_grip {dA[...,7][hold].mean():+.3f}, hold mean dv(mm/step) {np.round(dv[hold].mean(0)*1000,3)}')
```