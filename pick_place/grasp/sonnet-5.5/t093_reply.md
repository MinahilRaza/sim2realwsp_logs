HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6, and the policy's finger-speed-keyed closing behaviour is under-driven, so the hand moves before two-pad contact and tips the carton.

Run 91 gave two results:
- E1 at k=2.5 maps target finger speeds into the range the network saw in training: one finger's 99th percentile is 4.96 against 3.8 in training, the other is inside the training range. That supports k≈2.5 over 3.
- My training-trajectory proxy for release under the slow gripper is invalid at c=0. After the training gripper had already opened, those trajectories' a7 sequences no longer reflect holding, so the model predicts no release until step 499 and reports the final, already-placed position as "inside". I will not use the proxy for late releases.

The proxy stays valid where the edit predicts release before the recorded training release, and there it flags 5–6 of 75 trajectories landing outside at c≥0.75.

Before choosing c, I need to know whether these are real early-drop risks (opening far before the compartment) or proxy artefacts (predicted release after the training release). This run lists them: open step and release step against the training ones, release position, and which compartment edge they miss. If they are real early drops, the u235 gate is too permissive for some approach paths. I would then lower c or tighten the gate, for example by requiring that unit 235 be well above its midpoint.

```python
for c in [1.0]:
    for e in range(100):
        o,a,ph=tr['obs'][e],tr['actions'][e],tr['phases'][e]; t0=open_cmd(o,a,ph)
        if t0<0: continue
        tf_rec=finger_open_step(o,t0)
        if tf_rec<0: continue
        h1=H1[('TRAIN',e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7]-c*(h1[:,235]+0.99)
        g=tr['phase_first_step'][e][1]
        tf,ok=pred_open2(np.clip(z7,-1,1),g,499,sT,ucT)
        xy=o[min(tf+2,499),7:9]+LANDE['TARGET']
        if not inside(xy):
            neg=np.where(z7[g+5:]<0)[0]; tneg=g+5+neg[0] if len(neg) else -1
            print(f"ep {e} carry@{tr['phase_first_step'][e][3]} open_rec@{t0} tf_rec {tf_rec} | edited first z7<0 @{tneg} carton y there {o[tneg,8]:+.3f} u235 {h1[tneg,235]:+.2f} | pred tf {tf} ({'BEFORE' if tf<=tf_rec else 'after'} train release) xy {np.round(xy,3)} z {o[min(tf+2,499),9]:.3f}")
```