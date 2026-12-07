HYPOTHESIS: The target handle resists turning; its reaction shoves the compliant eef toward the robot, and because the policy lets the fingers (which close along the door–robot axis and in training cage the lever between them) drift shut in the target, the lever escapes the finger gap and the eef slides off at ≈0.9 rad before the latch releases; the half-closed fingers also spuriously attenuate the learned push.

The gripper behaves as a speed-limited integrator of sign(a7) (corr 0.76 between the number of "open" commands and the finger displacement; no direct-servo relation), so finger state is set by the sign balance of a7 — neutral in contact (p(a7>0)≈0.5) in both envs, which in training is harmless because the lever itself blocks the door-side finger, but in the target lets the fingers close past the lever (back finger at −2.1 cm while the lever centre is at −2.5 cm by t=80 in ep2). The fix is to make a7 reliably negative whenever the eef is near the handle and the door is closed, using h1 units selective for exactly that phase (186, 139, 255, 100: ≈−1 in approach, positive near, ≈−1 once the door is open) so the approach (close-then-open sequence) and door-open behaviour stay unchanged. I now compute a7 pre-activation statistics per phase and test a few hand-set shifts on those units for p(a7<0) in each phase and env.

```python
def a7_stats(Wx, label):
    out=[]
    for name,O,ph in (('TR',Otr,ph_tr),('TG',Otg,ph_tg)):
        a=policy_act(Wx,O.reshape(-1,64))[:,7].reshape(O.shape[0],O.shape[1])
        for p in ('approach','near','release','open'):
            out.append(f'{name}-{p}: mean {a[ph[p]].mean():+.2f} p(a7<0) {(a[ph[p]]<0).mean():.2f}')
    print(label); print('   '+' | '.join(out[:4])); print('   '+' | '.join(out[4:]))
a7_stats(W,'ORIGINAL')
units=[186,139,255,100]
print('unit activations (tr appr/near/rel/open | tg appr/near/rel/open):')
print(df[df.u.isin(units)][['u','w7','appr_tr','near_tr','rel_tr','open_tr','appr_tg','near_tg','rel_tg','open_tg']].round(2).to_string(index=False))
# distance-binned activation of candidate units in target (re-approach phases)
for u in units:
    print(f'unit {u} by distance bin TR/TG:', [ (round(float(H1tr[(D_tr<hi)&(D_tr>=lo)&(Otr[...,6]<0.3),u].mean()),2), round(float(H1tg[(D_tg<hi)&(D_tg>=lo)&(Otg[...,6]<0.3),u].mean()),2)) for hi,lo in bins])
cands={'G1: 186 -0.6':{186:-0.6}, 'G2: 186 -0.4,139 -0.3,255 -0.3':{186:-0.4,139:-0.3,255:-0.3}, 'G3: 186 -0.5,139 -0.3,255 -0.3,100 -0.3':{186:-0.5,139:-0.3,255:-0.3,100:-0.3}}
for lab,d in cands.items():
    Wx=dict(W); w2=W['W2'].copy()
    for u,v in d.items(): w2[7,u]+=v
    Wx['W2']=w2; a7_stats(Wx,lab)
```