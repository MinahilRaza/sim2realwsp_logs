HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing from the policy's usual close moment takes about 14 steps instead of about 6. The policy cannot hold the hand still that long, and its learned brake is a constant sideways push rather than a gate. Anticipation, i.e. a close command about 6–8 steps earlier, would restore a training-length closing after the hand arrives.

The approach geometry makes anticipation look geometrically feasible. In training the grip site descends slowly and steadily (0.2 cm/step) around the carton. It is at carton-top level (0.081 m above the centre) 12 steps before the close command, 0.075 at t0−8, 0.067 at t0−4 and 0.057 at t0, with the horizontal offset shrinking from 2.1 to 0.9 cm. If the slow target gripper started closing 8 steps early, the gap would be 0.069 at t0−4 and 0.060 at t0. Contact with a median-width carton (0.049) would then come around t0+4 to +5, about the same as in training (≈t0+6), while the fingers are already around the upper part of the carton. To implement this as a readout edit like the release one, I need a layer-1 unit that switches on specifically in the late approach, about 10–0 steps before the close command, and is off in the early approach, during the carry and around release. Such a unit would let the policy's own "about to grasp" representation trigger the close earlier. I will run the selectivity search on training data (windows: early approach t0−30..t0−15, late approach t0−10..t0, closing, hold, release/after) and report the timing profile of the best candidates. A unit with a sharp rise about 8–12 steps before t0, low elsewhere and small arm effect would make grasp anticipation implementable.

```python
prof={k:[] for k in ['early','late','close','hold','post']}
for e in range(100):
    t0=closeT.get(e); to=first_open_after_carry(tr,e); gs=tr['phase_first_step'][e,1]
    if t0 is None or t0<35 or to is None or gs<0 or to>480: continue
    h1=policy_forward(W,tr['obs'][e])[4]
    prof['early'].append(h1[t0-30:t0-15].mean(0)); prof['late'].append(h1[t0-10:t0].mean(0)); prof['close'].append(h1[t0:t0+6].mean(0))
    prof['hold'].append(h1[gs+10:to-5].mean(0) if to-5>gs+10 else h1[gs+10:gs+11].mean(0)); prof['post'].append(h1[to:to+40].mean(0))
P2={k:np.array(v) for k,v in prof.items()}; print('n',len(P2['late']))
mL=P2['late'].mean(0); oth=np.stack([P2[k].mean(0) for k in ['early','hold','post']])
selp=mL-oth.max(0); seln=oth.min(0)-mL; sel=np.maximum(selp,seln)
idx=np.argsort(-sel)[:10]
print('unit | late | early hold post | close | sel | W2[7] | armeff')
for u in idx: print(f"{u:3d} {mL[u]:+.2f} | {oth[0,u]:+.2f} {oth[1,u]:+.2f} {oth[2,u]:+.2f} | {P2['close'].mean(0)[u]:+.2f} | {sel[u]:.2f} | {W2m[7,u]:+.3f} | {armeff[u]:.3f}")
for u in idx[:3]:
    tr_=[]
    for e in range(100):
        t0=closeT.get(e)
        if t0 is None or t0<35: continue
        tr_.append(unit_trace(tr,e,u)[t0-24:t0+7])
    print('unit',u,'median trace t0-24..t0+6 (step 2):',np.round(np.median(np.array(tr_),0)[::2],2))
```