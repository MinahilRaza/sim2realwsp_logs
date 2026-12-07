HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's advance push, and the policy cannot back off because it reads aperture only from finger 2 (deep jams). In hold, the lever forces a one-sided grip that the policy reads as "closed", so it pulls less.

The per-unit decomposition shows that A1's jam relief and its grasp-stage side effect run through the same layer-0 units (correlation -0.53, mirror-signed). Both are spread over many units, and the single-unit sums (-16.5 / +14.2) are far below the full effect, so interactions dominate. A unit-selective remap cannot separate them. The side effect is inherent in reading finger 1 linearly, because the asymmetry flips sign between jams and grasps. The remaining question is whether that side effect (about +13 mm lateral push when finger 1 is pushed more open than finger 2) is harmful or helpful physically. If a positive lateral push re-centres the lever (reduces q1 + q2) during grasp and hold, it counteracts exactly the one-sided grip that weakens the target hold. I will test this with a descriptive regression on recorded data: the next-step change of finger asymmetry Δ(q1 + q2) against the recorded lateral push, in grasp, turn, pull and hold states, for both environments. A negative slope would make the side effect beneficial (it re-centres). A positive slope would mean A1 worsens the one-sided grip, and I would then need to reconsider.

```python
from scipy import stats
def asym_reg(Ob, Ac, ph_, label):
    for k_, nm_ in [(0,'grasp'),(1,'turn'),(2,'pull'),(3,'hold')]:
        X_=[]; Y_=[]
        for e in range(Ob.shape[0]):
            for t in range(499):
                if ph_[e,t]!=k_: continue
                if k_==0 and not (np.linalg.norm(Ob[e,t,h2e])<0.06 and (Ob[e,t,60]+Ob[e,t,61])>0.005): continue
                X_.append(cmd_local(Ob,Ac,e,t)[1]*1000); Y_.append(1000*((Ob[e,t+1,60]+Ob[e,t+1,61])-(Ob[e,t,60]+Ob[e,t,61])))
        X_=np.array(X_); Y_=np.array(Y_)
        if len(X_)<20: print(f'  {label} {nm_}: n={len(X_)}'); continue
        r_=stats.linregress(X_,Y_)
        print(f'  {label} {nm_:5s}: n={len(X_):5d} slope d(asym)/d(lat) = {r_.slope*10:+.3f} mm per 10mm push (p={r_.pvalue:.1e}), mean asym-rate {Y_.mean():+.3f} mm/step')
asym_reg(Otr, Atr, ph_tr, 'TRAIN ')
asym_reg(Otg, Atg, ph_tg, 'TARGET')
```