HYPOTHESIS: the spring's handle lag puts the hand lower/forward relative to the handle site early in the turn, a geometry the policy learned to read as "handle turned → grasp and pull", so it closes the fingers prematurely, the rear finger loses its hook on the lever, the hand slides off and the handle springs back.

A plain a7 bias is too blunt: −0.5 is needed to neutralise the closing drive in the target turn, but it also flips the approach-phase gripper command (+0.28 → −0.2), which would make the policy approach with open fingers and change the first-contact geometry it was trained with. I therefore want a phase-specific route: decompose the a7 output into per-hidden-unit contributions W2[7,j]·h1_j averaged over training-turn, target-turn, training-approach and training-pull states to find the units that supply the extra closing drive in the target turn (and whether they are the same units that drive closing in the training pull phase), then identify which inputs activate them. If a small set of units carries the premature "grasp" signal and is driven by the hand-below-handle offset, attenuating them is a targeted fix.

```python
def hidden(Wd,X):
    x,pre0,h0,pre1,h1,out=policy_forward(Wd,X); return h0,h1,out
sets={'tr_turn':Xt,'tg_turn':Xg,'tr_appr':o_tr[appr_tr][::5],'tr_pull':o_tr[pull_tr][::5],'tg_fail_turn':o_tg[turn_mask(o_tg)&(np.arange(20)[:,None]!=1)&(np.arange(20)[:,None]!=19)]}
H1={k:hidden(W,v)[1] for k,v in sets.items()}
C={k:W2[7][None,:]*H1[k] for k in sets}  # contributions per unit
d=C['tg_turn'].mean(0)-C['tr_turn'].mean(0)
order=np.argsort(-np.abs(d))
print("total a7 contribution sum: tr_turn %.3f tg_turn %.3f tr_appr %.3f tr_pull %.3f (b2=%.3f)"%(C['tr_turn'].sum(1).mean(),C['tg_turn'].sum(1).mean(),C['tr_appr'].sum(1).mean(),C['tr_pull'].sum(1).mean(),b2[7]))
print("unit  W2[7,j]  contrib tr_turn tg_turn tr_appr tr_pull | h1 mean tr_turn tg_turn tr_appr tr_pull")
for j in order[:15]:
    print(f"{j:3d} {W2[7,j]:+.3f}  {C['tr_turn'][:,j].mean():+.3f} {C['tg_turn'][:,j].mean():+.3f} {C['tr_appr'][:,j].mean():+.3f} {C['tr_pull'][:,j].mean():+.3f} | {H1['tr_turn'][:,j].mean():+.2f} {H1['tg_turn'][:,j].mean():+.2f} {H1['tr_appr'][:,j].mean():+.2f} {H1['tr_pull'][:,j].mean():+.2f}")
print("sum of top-15 diffs:", d[order[:15]].sum().round(3), " total diff:", d.sum().round(3))
```