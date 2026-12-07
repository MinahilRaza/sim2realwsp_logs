HYPOTHESIS: the velocity-reading rescale (about 1.4x) is needed for the a7 gate, but because velocity processing is shared across the arm and gripper outputs, it raises the arm's loop gain, so it has to be paired with a reduction of how strongly the arm acts (arm output scale g).

The velocity pathway is spread over about 150 hidden units (90% of the effect), and those units drive the arm and a7 together: the per-unit correlation between the two contributions is 0.45 and none of the top 20 a7 units is arm-quiet. So the arm and a7 velocity pathways cannot be edited separately at the hidden-unit level. The remaining option is to change how strongly the arm acts, which scales the arm loop gain without touching what a7 reads. I will compute the local arm-loop spectral radius for the target plant over oscillating target states for combinations of the velocity rescale c and the arm output scale g. I also record how much slower the arm becomes: the mean arm action magnitude on the target observations, as a proxy for speed. The target is a combination with radius clearly below 1, a7 gate restored, and only a moderate loss of arm drive.

```python
import numpy as np
eps_l=[3,4,6,7,8,12,17]; tst=list(range(30,100,7))
mag0=np.abs(policy_act(W,O_tg[:,:300].reshape(-1,64))[:,:7]).mean()
print('baseline arm mean|a| on target obs (steps<300): %.3f'%mag0)
print('  c    g  |  loop radius mean  median  frac>1  | arm mean|a| ratio  | frac saturated arm | a7 sign dis (matched)')
res={}
for c in [1.0,1.4]:
    for g in [1.0,0.7,0.5,0.4,0.3]:
        Wc=gain_arm(remap_inputs(*lead_map(c,0.0,None)),g)
        st=loop_rho_stats(Wc,eps_l,tst,P_tg)
        Pc=policy_act(Wc,O_tg[:,:300].reshape(-1,64))
        sat=(np.abs(Pc[:,:7])>0.99).mean()
        a7d=((policy_act(Wc,Tt)[:,7]>0)!=(Aint[:,7]>0)).mean()
        res[(c,g)]=st
        print(f' {c:.1f}  {g:.1f} |   {st[0]:.2f}     {st[1]:.2f}    {st[2]:.2f}   |  {np.abs(Pc[:,:7]).mean()/mag0:.2f}     |  {sat:.2f}  | {a7d:.3f}')
```