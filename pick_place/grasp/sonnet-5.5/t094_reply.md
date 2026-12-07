HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6, and the finger-speed-keyed closing behaviour is under-driven, so the hand moves before two-pad contact and tips the carton.

Run 92 showed that the 5 flagged early drops are mostly an artefact of my proxy. Applying the target integrator to training a7 sequences assumes the slow command had only about 20 steps to wind up from fully open before carry. In those training trajectories it is still near the opening level, so any negative a7 opens at once. In the real target the grasp itself takes longer, and the command has been held closed for 60–80 steps before the approach (seed 1: close at 95, open at 173), so it is saturated.

The run also shows that unit 235 is more a "progress toward the target bin" signal than pure carton y. It already reads +0.55 to +1.0 at y≈-0.03 to -0.07 in some episodes, so the gate can fire before the carton reaches the bin.

The consistent test assumes a saturated command. Release then comes D = 14–18 steps after the first sustained negative a7 (at least 3 steps). I count landings only where that falls before the recorded training release, where the trajectory is still valid. Releases after that point are not early-drop risks, because the carton is already over the compartment.

If c≤1.25 gives essentially no early landings outside even at D=14, the lead is safe for unseen target episodes. Otherwise I lower c.

```python
def early_risk(c, D, eps=range(100)):
    n=0; bad=[]; checked=0
    for e in eps:
        o,a,ph=tr['obs'][e],tr['actions'][e],tr['phases'][e]; t0=open_cmd(o,a,ph)
        lf=tr['phase_first_step'][e][2]
        if t0<0 or lf<0: continue
        tf_rec=finger_open_step(o,t0)
        if tf_rec<0: continue
        n+=1
        h1=H1[('TRAIN',e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7]-c*(h1[:,235]+0.99)
        neg=z7<0; tneg=-1
        for t in range(lf, 497):
            if neg[t] and neg[t+1] and neg[t+2]: tneg=t; break
        if tneg<0: continue
        rel=tneg+D
        if rel+2<=tf_rec:
            checked+=1
            xy=o[rel+2,7:9]+LANDE['TARGET']
            if not inside(xy): bad.append((e,tneg,t0,np.round(xy,3)))
    return n,checked,bad
for c in [0.75,1.0,1.25,1.5]:
    for D in [14,16,18]:
        n,ch,bad=early_risk(c,D)
        print(f"c={c:.2f} D={D}: n={n} releases before train release (valid) {ch}, landing outside {len(bad)} {bad[:4]}")
```