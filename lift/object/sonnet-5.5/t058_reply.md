HYPOTHESIS: The remaining misses are approach-accuracy errors. Train failures close with the cube about 1 cm behind the hand in x (gx ≈ −0.013) or with a stall, and there is no single decision variable to sharpen. The closing is timed by anticipation, with the hand still moving at 2.5 mm/step. So I stop looking for a mode-A weight fix, since none is both safe and verifiable offline. I focus on making sure the submitted edit (E1 + E2) has no unintended side effects, especially on the gripper sign.

I will run a full offline audit of the saved edit against the original weights on all 120 recorded episodes. The audit covers three things. (1) The gripper row: the edit should not alter a_grip, and I count sign flips in the approach and near the close. (2) Per-phase mean |Δa| on the joints, split into approach, near-close and hold. (3) The structure of the edit: which tensors and entries changed, and that the b0 change equals the exact input shift for obs 2 and 9. A non-zero sign-flip count in the approach, or edits outside unit 125 and the b0 shift, would refute my belief that the edit is minimal and gated.

```python
for n in NAMES:
    a=load(n); o=load_original(n); d=a-o
    print(n, 'changed entries:', int((np.abs(d)>0).sum()), ' max|d| %.5f'%np.abs(d).max())
d2=load('W2')-load_original('W2'); db2=load('b2')-load_original('b2')
print('W2 changed columns:', np.where(np.abs(d2).sum(0)>0)[0], ' column 125 delta:', np.round(d2[:,125],4))
print('b2 delta:', np.round(db2,4))
db0=load('b0')-load_original('b0'); W0o=load_original('W0')
sdv=np.sqrt(NORM['obs_var']+NORM['epsilon'])
pred=-(W0o[:,2]*0.0035/sdv[2]+W0o[:,9]*0.0035/sdv[9])
print('b0 delta == exact input shift of obs2,obs9 by -3.5mm ?', np.allclose(db0,pred,atol=1e-6), ' max diff', np.abs(db0-pred).max())
# per-phase audit
for nm,O,A,fc in (('train',Otr,Atr,fc_tr),('target',Otg,Atg,fc_tg)):
    Ao=acts(Wo,O); Ae=acts(Wc,O)
    ph=np.zeros(O.shape[:2],int)   # 0 approach, 1 near-close, 2 hold
    for e in range(O.shape[0]):
        ph[e,:]=2; ph[e,:fc[e]-10]=0; ph[e,fc[e]-10:fc[e]+25]=1
    for p,lab in enumerate(('approach','near-close','hold')):
        m=ph==p
        dj=np.abs((Ae-Ao)[...,:7][m]).mean(0); dg=(Ae-Ao)[...,7][m]
        flips=((Ao[...,7][m]<=0)!=(Ae[...,7][m]<=0)).sum()
        print(f'{nm:6s} {lab:10s} n={m.sum():6d} mean|dA_joint| {np.round(dj,3)} | dA_grip mean {dg.mean():+.4f} max|{np.abs(dg).max():.4f}| sign flips {flips}')
```