HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's grasp is a configuration/velocity-driven timed plunge whose depth is not servoed on any height or carton cue, so on the shorter carton it closes around the top edge; neither perceived hand height nor the carton-height inputs coherently change the descent command.

Perceiving the arm as 1-3 cm higher (either joint-space direction, or single joints j2/j4/j6 that move the hand 2-3 cm) changes the commanded descent incoherently (median ≈ 0, ±6 mm spread) — so there is no position servo to shift, and I must understand the plunge itself. Two possibilities: the action outputs are saturated (clipping masks the counterfactual sensitivity), or the plunge is genuinely velocity-fed. I will check output saturation (fraction of |a| ≥ 0.99 per joint during approach and plunge), look at the pre-clip outputs under the same counterfactuals, and inspect which hidden units in h1 are most responsible for the vertical command during the plunge (contribution W2[j,:]*h1 projected on the Jacobian z row) — to find the units/pathways that could be rescaled to deepen the plunge.

```python
Ap = policy_act(W, Of)  # final-descent (plunge) actions, train
Aa = policy_act(W, Oa)  # approach actions
print('saturation fraction |a|>=0.99 per output, plunge :', (np.abs(Ap) >= 0.99).mean(axis=0).round(2))
print('saturation fraction |a|>=0.99 per output, approach:', (np.abs(Aa) >= 0.99).mean(axis=0).round(2))
x, pre0, h0, pre1, h1, out = policy_forward(W, Of)
print('pre-clip output pct 10/50/90 per joint (plunge):'); print(np.percentile(out,[10,50,90],axis=0).round(2))
# pre-clip sensitivity to perceived height +2cm and to rel z +1.85cm on plunge samples: convert pre-clip joint outputs to dz via Jacobian
def preclip_dz(Oin):
    _,_,_,_,_,o = policy_forward(W, Oin)
    return np.array([jac(Oin[k,14:21]) @ (0.05*o[k,:7]) for k in range(len(Oin))])[:,2], o[:,7]
dz0, g0 = preclip_dz(Of)
for name, Op in [('perceive +2cm (pinv)', perceive_higher(Of, 0.02)), ('rel z +1.85cm', variants['rel z +1.85cm'][mask]), ('both target-like', variants['both (target-like)'][mask]), ('j2 +0.05rad', None)]:
    if Op is None:
        Op = Of.copy(); Op[:,15] += 0.05; Op[:,22] = np.cos(Op[:,15]); Op[:,29] = np.sin(Op[:,15])
    dz1, g1 = preclip_dz(Op)
    print(f'{name:22s}: pre-clip dz delta pct 10/50/90 {np.percentile(1000*(dz1-dz0),[10,50,90]).round(2)} mm; a7 preclip delta pct {np.percentile(g1-g0,[10,50,90]).round(3)}')
```