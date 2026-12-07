HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The lateral-gain analysis shows the action changes would concentrate in joint 3 (the eef-y mover) with heavy saturation (29% of approach states at 2×) — a large behavioural change for an uncertain gain (collisions predicted 34%→20% at 1.5×, ~75% of which recover anyway), so I set the lateral edit aside as optional and finalise the hover fix. I will now predict, with the quasi-static equilibrium model, the hover cube height per target episode under A+B plus the perceive-lower shift of 0.5/1.0/1.5 cm (the physical sag estimate is ~1.2 cm), and the corresponding training hover heights (which must stay within the range seen in training, ≤0.89 m), then pick the shift that lifts the lowest target episodes clearly above the threshold without pushing training hovers out of distribution.

```python
def predict_hover(Wd, o, idxs, ref_h):
    out=[]
    for i in idxs:
        O = o[i,-100:,:]; need = vz(act(O)).mean()
        d,_ = eq_height(Wd, O, need); out.append(ref_h[i] + d)
    return np.array(out)
tr_succ_idx = np.where(succ_tr)[0]
for dz_shift in [0.0, -0.005, -0.010, -0.015]:
    Wd = perceive_lower(build(1.258), dz_shift) if dz_shift != 0 else build(1.258)
    ptg = predict_hover(Wd, otg, held_eps, htg.cubez.values)
    ptr = predict_hover(Wd, otr, tr_succ_idx, htr.cubez.values)
    print('A+B+D(%.3f): target hover cube z pred: mean %.4f min %.4f  (#<0.845: %d/19) | train pred: mean %.4f max %.4f #>0.89: %d' % (
        dz_shift, ptg.mean(), ptg.min(), (ptg<0.845).sum(), ptr.mean(), ptr.max(), (ptr>0.89).sum()))
    print('     eps 1,10,15 ->', np.round([ptg[list(held_eps).index(e)] for e in [1,10,15]],4))
```