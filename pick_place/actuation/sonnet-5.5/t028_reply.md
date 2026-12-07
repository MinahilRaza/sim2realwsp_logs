HYPOTHESIS: in the target the policy reads stale, weak velocity signals (about 0.7x scale and 2 steps late), so its velocity-gated decisions (a7 and arm braking) fire at the wrong geometry. Rescaling the velocity reading and adding a lead term that extrapolates it 2 steps ahead should recover most of the intended slow actions.

The gripper-loop analysis supports the delay story. With the gain of about 100 per metre that the policy shows at target states, the a7-width loop over the target plant (delay 2) is marginal: spectral radius 0.97 and period about 14 steps. Over the training plant (delay 0) it is stable at 0.78. The observed a7 oscillation has a period of about 12 steps. The loop is a relay-like command, though (the gripper integrates the sign of a7), so cutting the gain alone is not a clean fix. The more reliable lever is the velocity reading itself, which swapping showed carries most of the discrepancy. Next I will scan the family v' = c·(v + τ·acc), with acc' = c_a·acc. Here τ is the extrapolation lead in seconds (0.1 s equals 2 steps) and c the scale. I score each on the matched (target obs, training obs) pairs (arm and a7 discrepancy from the intended action) and on the premature-close curve. The best setting should reduce a7 sign disagreement well below the 23% baseline without raising the arm discrepancy.

```python
import numpy as np
Aint = policy_act(W,Tr); base=policy_act(W,Tt)
def lead_map(c=1.0, tau=0.0, ca=None, cg=1.0):
    """v' = c*(v + tau*acc) ; acc' = ca*acc (default ca=c) ; gripper qvel' = cg*qvel."""
    ca = c if ca is None else ca
    Rm=np.eye(64)
    for j in range(7):
        iv=35+j; ia=42+j
        Rm[iv,iv]=c; Rm[iv,ia]=c*tau
        Rm[ia,ia]=ca
    for i in (62,63): Rm[i,i]=cg
    return Rm, np.zeros(64)
def metrics(Wc):
    Ae=policy_act(Wc,Tt)
    return np.abs(Ae[:,:7]-Aint[:,:7]).mean(), np.abs(Ae[:,7]-Aint[:,7]).mean(), ((Ae[:,7]>0)!=(Aint[:,7]>0)).mean()
print('baseline (orig):  arm %.3f  a7 %.3f  a7 sign dis %.3f'%metrics(W))
print(' c    tau   ca  | arm|d|  a7|d|  a7 sign dis | premature close frac (dist 0.10-0.13, 0.13-0.17, 0.17-0.25)')
print(' TRAIN ref curve:',curve(Otr,Ptr_all,mtr)[3:])
for c in [1.0,1.2,1.4,1.7]:
    for tau in [0.0,0.05,0.1,0.15]:
        for ca in [None,1.0]:
            Wc=remap_inputs(*lead_map(c,tau,ca)); a_,b_,c_=metrics(Wc)
            P=policy_act(Wc,O_tg.reshape(-1,64)).reshape(20,500,8)
            cv_=curve(O_tg,P,mtg)[3:]
            print(f' {c:.1f}  {tau:.2f}  {"c" if ca is None else "1"}  |  {a_:.3f}  {b_:.3f}  {c_:.3f}   | {cv_}')
```