HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. A gripper-opening gate driven by the policy's own "handle engaged" unit 248 restores those drives.

The gate's effect is consistent across episodes, not carried by a few. Every one of the 18 target failure episodes moves from a turning drive of 0.19-0.38 to 0.78-1.02 at δ = 0.6. The two target successes stay high (1.38 / 1.59), the same level as the training turning drive. Training approach behaviour is essentially untouched, with only 0.3% of gripper commands changing sign.

The main side effect is the hold phase once the door is open. In training the policy closes its fingers on the lever there, while with the gate they stay open (99.6% of commands change sign). Before saving I need to confirm this cannot make the policy push the door shut or move erratically while holding it. I will compare, in training and target open-phase states, the closed-loop arm actions under the edit with the original:
- the per-joint mean change,
- the projection on the door-opening (pull) direction,
- the share of states that would push the door closed (negative pull projection).

If the hold actions stay in the opening direction, with no rise in closing-direction states, the side effect is benign and I will save A248 at δ = 0.6 as the first candidate.

```python
Wa=gate_edit(248,0.6)
for name,X in [('train open',otr[lab_tr=='open']),('target open',otg[lab_tg=='open']),('train pull',otr[lab_tr=='pull']),('train turn',Xtr)]:
    Xs=X[np.random.default_rng(6).choice(len(X),min(1200,len(X)),replace=False)]
    A0=cl_actions(W0,Xs); A1=cl_actions(Wa,Xs)
    print(f'{name:11s} mean a orig {A0.mean(0).round(2)}  edit {A1.mean(0).round(2)}  |da| {np.abs(A1-A0).mean(0).round(2)}  pull-proj<0 frac {(A0@u_pull<0).mean():.3f}->{(A1@u_pull<0).mean():.3f}')
```