HYPOTHESIS: E1 is a small, harmless calibration. The gripper audit shows that the hold-phase a_grip dither (20% of steps ≤ 0 in train, 27% in target, almost all single-step runs) is essentially unchanged by the edit. Runs of length ≥ 3 are 37 against 39 in train and 23 against 23 in target, so the grip force is not affected.

I want to separate the contributions of the two edits to the commanded Cartesian motion, since the audit blended them. Using the FK Jacobian, I will compute the commanded eef displacement change (mm/step) by phase for E1 alone, with b0 changed and W2/b2 original, and for E2 alone, with W2/b2 changed and b0 original. I also want the effect of E1 on the quantity it was designed for, the hold height equilibrium. If E1's hold effect is a small upward push of order 0.1–0.5 mm/step, it is a negligible refinement. If E1 contributes several mm/step to the hold, my attribution of the hold repair to E2 is wrong and the hold equilibrium estimate must be redone.

```python
Wc_all={n:load(n) for n in NAMES}
W_E1={n:(load(n) if n=='b0' else load_original(n)) for n in NAMES}
W_E2={n:(load(n) if n in('W2','b2') else load_original(n)) for n in NAMES}
def dcart(Wnew, O, Jm):
    Ao=acts(Wo,O); An=acts(Wnew,O)
    return 0.05*np.einsum('etij,etj->eti',Jm,(An-Ao)[...,:7])*1000
for nm,O,fc,Jm in (('train',Otr,fc_tr,Jtr),('target',Otg,fc_tg,Jtg)):
    ph=np.zeros(O.shape[:2],int)
    for e in range(O.shape[0]):
        ph[e,:]=2; ph[e,:fc[e]-10]=0; ph[e,fc[e]-10:fc[e]+25]=1
    for lab,Wn in (('E1 only',W_E1),('E2 only',W_E2),('E1+E2',Wc_all)):
        dC=dcart(Wn,O,Jm)
        s=f'{nm:6s} {lab:7s}'
        for p,pl in enumerate(('appr','near','hold')):
            m=ph==p
            if p==2: m=m&(O[...,2]>0.84)
            s+=f' | {pl}: dC(x,y,z) {np.round(dC[m].mean(0),2)}'
        print(s)
```