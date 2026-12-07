HYPOTHESIS: the target cube is ~17-20% larger; the correspondingly wider finger spacing while holding is read by the network as "not yet grasped" and suppresses its lift command, so the heavier cube hovers lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent barely corrects lateral error along the finger axis.

The affine remap about the open limit (slope 1.258) leaves the approach untouched (|Δa| < 0.01) but raises the target hover lift command only from 0.00043 to 0.00048, whereas direct substitution of symmetric training-like finger positions (±0.0205) gave 0.00077 — so the remap as computed does not reproduce the substitution, probably because the actual target hold positions are asymmetric (e.g. 0.0246/−0.029) and/or the network responds differently to the two fingers; the pure scaling (0.855) does better for diagonal grasps but perturbs the approach. I will now measure the network's response to each finger position separately and jointly on the target hover states (vary q1 alone, q2 alone, both), and see what the remap produces per episode versus the actual hold positions, so I can design a remap that reproduces the substitution effect. The outcome should tell me whether the lift suppression comes from one finger's reading (asymmetric sensitivity) or from the sum.

```python
print('target hover actual qpos per held ep (q1,q2):')
for i in held_eps[:19]:
    q = otg[i,-100:,56:58].mean(0); print('  ep %2d q1=%.4f q2=%+.4f  sum=%.4f' % (i, q[0], q[1], q[0]-q[1]))
print('train succ hover qpos mean:', otr[succ_tr,-100:,56:58].mean((0,1)).round(4))
O = O_hover_tg
def vz_with(q1=None,q2=None):
    O2=O.copy()
    if q1 is not None: O2[:,56]=q1
    if q2 is not None: O2[:,57]=q2
    return vz(act(O2)).mean()
print('base', round(vz_with(),5))
for q in [0.04,0.03,0.025,0.0205,0.015,0.01,0.0]:
    print('q1=%.4f only: %.5f | q2=%+.4f only: %.5f | both: %.5f' % (q, vz_with(q1=q), -q, vz_with(q2=-q), vz_with(q,-q)))
# sensitivities via normalized-input gradient-free finite differences on W0 pathway: effective linear weight of each finger input
print('norm mu/sd q1,q2:', mu[56:58].round(4), sd[56:58].round(4))
```