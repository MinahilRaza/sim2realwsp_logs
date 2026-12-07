HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s), so contact displaces them asymmetrically. The policy reads the gripper only through finger 2, so it pins the blocked handle-side finger 1 against the lever during the approach and under-pulls during the hold.

The first version of fallback B failed offline. Its side effects are tiny outside the approach, as intended (later-phase |Δa| ≤ 0.009, a7 sign agreement ≥ 0.98). But it didn't relieve the jams, and it made episode 5 worse (y push +49 mm, z -29 mm). The likely reason: a 40 mm retreat needs joint actions of order 1, so adding it to policy outputs that are already near ±1 saturates the clip and distorts the direction. Removing the two repurposed units may also contribute. To compare B fairly against A1, I'll separate these effects. That means B with unit removal only (no reflex), and B with reflex magnitudes scaled to 0.3, 0.6 and 1.0. I'll also check the detector's activation in each jam episode. If unit removal alone is harmless and some reflex scale gives A1-like relief, B is a viable comparison. If clipping always distorts it, that itself is a reason to prefer the input-pathway fix, which works through the policy's own computation.

```python
def build_B2(base, scale=1.0, theta=0.012, kappa=200.0, gamma=1.5, reflex=True):
    Wd=build_B(base,theta,kappa,gamma)
    Wd['W2'][:,k1]=np.concatenate([a_reflex*scale,[-1.0]]) if reflex else 0.0
    return Wd
for e,sl in [(7,slice(40,86)),(5,slice(50,250)),(16,slice(39,49)),(9,slice(40,280))]:
    S=Ot[e,sl]; r=policy_forward(build_B2(Wor), S); print('ep',e,'detector h0 mean', np.asarray(r[2])[:,k0].mean().round(2), ' relay h1', np.asarray(r[4])[:,k1].mean().round(2))
jam_report(build_B2(Wor,reflex=False),'B no-reflex')
for sc in [0.3,0.6,1.0]:
    jam_report(build_B2(Wor,scale=sc),f'B scale {sc}')
# direct check: preclip arm outputs in jam ep5 orig vs B
S=Ot[5,50:250]
o0=np.asarray(policy_forward(Wor,S)[5]); o1=np.asarray(policy_forward(build_B2(Wor),S)[5])
print('ep5 preclip mean orig', o0.mean(0).round(2)); print('ep5 preclip mean B   ', o1.mean(0).round(2))
```