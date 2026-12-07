HYPOTHESIS: In the target the hold-detector gate (layer-1 unit 125) is not reliable. It is under 0.9 in 17.8% of hold steps, against 0.5% in train. In the marginal episodes 10 and 15, the ones that need the payload feed-forward most, it sits at 0.36–0.95. The likely cause is a shifted input, for example the wider held finger reading (0.050–0.070 against 0.042) or the lower g2c z.

Run 54 shows this is a real weakness of E2 as implemented: it scales the feed-forward by (1+g)/2, so the correction is weakest exactly where it is needed. Because the gate is a native unit that already reads the changed environment through its inputs, the principled repair is to find which shifted inputs push its pre-activation down and calibrate those inputs. That is better than adding a new gate. I will decompose the target-minus-train difference of pre1[125] over input features, using finite-difference sensitivities in target hold states times the mean feature shifts between hold in the target and in train. If a few features carry most of the deficit, the gate is fixable by input calibration. If it is diffuse, I will pick a different gating unit.

```python
def pre1_125(W,O):
    return policy_forward(W, O.reshape(-1,60))[3][:,125].reshape(O.shape[:-1])
Pe_tr=pre1_125(Wc,Otr); Pe_tg=pre1_125(Wc,Otg)
hd_tr=np.zeros(Pe_tr.shape,bool); hd_tg=np.zeros(Pe_tg.shape,bool)
for e in range(100): hd_tr[e,fc_tr[e]+25:]=True
for e in range(20):  hd_tg[e,fc_tg[e]+25:]=True
hd_tr&=Otr[...,2]>0.84; hd_tg&=Otg[...,2]>0.84
print('pre1[125] hold: train mean %.2f p5 %.2f | target mean %.2f p5 %.2f p50 %.2f'%(Pe_tr[hd_tr].mean(),np.percentile(Pe_tr[hd_tr],5),Pe_tg[hd_tg].mean(),np.percentile(Pe_tg[hd_tg],5),np.median(Pe_tg[hd_tg])))
# finite-difference sensitivity of pre1[125] to each of the 60 inputs in target hold states (subsample)
rng=np.random.default_rng(1); Ot=Otg[hd_tg]; sub=Ot[rng.choice(len(Ot),600,replace=False)]
sdv=np.sqrt(NORM['obs_var']+NORM['epsilon'])
sens=np.zeros(60)
for j in range(60):
    d=sdv[j]*0.05
    op=sub.copy(); om=sub.copy(); op[:,j]+=d; om[:,j]-=d
    sens[j]=((policy_forward(Wc,op)[3][:,125]-policy_forward(Wc,om)[3][:,125])/(2*d)).mean()
mu_tr=Otr[hd_tr].mean(0); mu_tg=Otg[hd_tg].mean(0)
attr=sens*(mu_tg-mu_tr)       # contribution of each feature's mean shift to pre1[125] (linear approx)
names=[None]*60
for k,sl in OBS_FIELDS.items():
    for i,j in enumerate(range(sl.start,sl.stop)): names[j]=f'{k}[{i}]'
order=np.argsort(-np.abs(attr))[:14]
print('total linear attribution', attr.sum().round(3), ' actual mean diff', (Pe_tg[hd_tg].mean()-Pe_tr[hd_tr].mean()).round(3))
for j in order: print(f'{names[j]:>22s} shift {mu_tg[j]-mu_tr[j]:+.5f}  sens {sens[j]:+.2f}/unit  -> {attr[j]:+.3f}')
```