HYPOTHESIS: in the target the grasp is pushed to the finger-0 limit (q0 = 0.039, q1 ≈ −0.001, versus 0.024 and −0.007 in training), the policy reads this pinned geometry through finger 1's channel as "grip nearly closed", and its hold-phase a7 and pull effort drop.

The counterfactual supports this. Putting training-like finger readings into the target hold-phase observations recovers 56% of the a7 gap and 42% of the joint-3 pull gap, and finger 1's reading alone accounts for most of that. Target hold-phase a7 is 0.35 vs 0.58 and the joint 2/3 pull is 0.52/0.78 vs 0.70/0.91. The edit I can derive without searching is the finger-asymmetry correction I already wrote down: q1' = q1 − γ(q0 + q1). It is exactly neutral in symmetric phases, and γ is fixed by physics instead of tuned. Equalising the q1-slot reading between the target hold (q0 = 0.0394, q1 = −0.0008) and the training hold (0.0242, −0.0072) gives γ = (0.0072 − 0.0008) / (0.0386 − 0.0170) ≈ 0.30. I'll evaluate γ = 0.30 offline (and only that, plus the minimal γ = 0.15 for context): training-phase action changes, target hold-phase action gap closure against the training hold actions, and the stalled-state sweep effect.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
s_tr_hold=0.0242+(-0.0072); s_tg_hold=0.0394+(-0.0008)
gamma_phys=((0.0072-0.0008)/(s_tg_hold-s_tr_hold)); print('derived gamma = %.3f'%gamma_phys)
G=0.30
We=make_edit(G)
# (a) training obs: change by phase
Ot=tr['obs']; print('\n(a) TRAIN100 gamma=%.2f  |d a| by phase (joints0-6, a7), sign flips of a7, mean d a7'%G)
for lo,hi in [(0,30),(30,60),(60,150),(150,260),(260,500)]:
    X=Ot[:,lo:hi].reshape(-1,64); a0=policy_act(W0,X); a1=policy_act(We,X)
    print('  t %3d-%3d |da| %s flips %.3f  d a7 %+.3f'%(lo,hi,np.abs(a1-a0).mean(0).round(3),(np.sign(a1[:,7])!=np.sign(a0[:,7])).mean(),(a1[:,7]-a0[:,7]).mean()))
# (b) target hold phase: gap closure versus training hold actions
Xtg=hold_obs(O_tg,succ_tg); Xtr=hold_obs(tr['obs'],succ_tr)
a_tr=policy_act(W0,Xtr).mean(0); a_tg0=policy_act(W0,Xtg).mean(0)
print('\n(b) hold t=260-500, mean actions:  train(orig) %s'%a_tr); print('    target orig %s'%a_tg0)
for g in [0.15,0.30]:
    Wg=make_edit(g); a_tg1=policy_act(Wg,Xtg).mean(0); a_tr1=policy_act(Wg,Xtr).mean(0)
    print('    target edited g=%.2f %s | train edited %s'%(g,a_tg1,a_tr1))
    print('        gap closure (|target-train| before -> after) per dim: %s -> %s'%(np.abs(a_tg0-a_tr).round(3),np.abs(a_tg1-a_tr).round(3)))
# (b2) per-phase for target obs: change by phase
print('\n(b2) TARGET20 gamma=%.2f |d a| by phase'%G)
for lo,hi in [(0,30),(30,60),(60,150),(150,260),(260,500)]:
    X=O_tg[:,lo:hi].reshape(-1,64); a0=policy_act(W0,X); a1=policy_act(We,X)
    print('  t %3d-%3d |da| %s flips %.3f  d a7 %+.3f'%(lo,hi,np.abs(a1-a0).mean(0).round(3),(np.sign(a1[:,7])!=np.sign(a0[:,7])).mean(),(a1[:,7]-a0[:,7]).mean()))
# (c) stalled target states
print('\n(c) stalled target states (mm/step), gamma=%.2f'%G)
for e,(lo,hi) in {5:(50,100),14:(55,110),7:(55,100),9:(55,120)}.items():
    X=O_tg[e,lo:hi]; a0=policy_act(W0,X); a1=policy_act(We,X)
    print('  ep %2d base %s a7 %+.2f -> %s a7 %+.2f'%(e,cart_cmd(a0).mean(0).round(1),a0[:,7].mean(),cart_cmd(a1).mean(0).round(1),a1[:,7].mean()))
# (d) stuck states in TRAIN (deadlock): does edit change commands there?
for e,(lo,hi) in {9:(150,400),34:(80,300),49:(80,400)}.items():
    X=tr['obs'][e,lo:hi]; a0=policy_act(W0,X); a1=policy_act(We,X)
    print('  train deadlock ep %2d base %s a7 %+.2f -> %s a7 %+.2f'%(e,cart_cmd(a0).mean(0).round(1),a0[:,7].mean(),cart_cmd(a1).mean(0).round(1),a1[:,7].mean()))
```