HYPOTHESIS: pairing the velocity-reading rescale (c) with a reduced arm output scale (g) addresses both causes. The rescale restores the arrival gate that a7 depends on, and the output reduction brings the delayed arm loop below instability. I now need to check that this holds across many initial states and not only the 7 episodes I used.

For c=1.4 the arm-loop radius is 1.11 without output reduction (worse than the original 1.03), but 0.91 at g=0.5 and 0.86 at g=0.4 with the same a7 gate improvement (matched a7 sign disagreement 0.138). The arm drive stays at 82% and 73% of the original. To avoid tuning to a few episodes, I will evaluate the radius with the target plant at states sampled from all 20 target episodes (every step window from 20 to 250) and from all 100 training episodes (a much broader set of start positions), for a finer grid of c and g. I will also count the premature-close fraction on all target episodes. I want a (c, g) pair where the radius is below 1 across both state sets, not just on average, with c near the physical 1/0.71 = 1.4.

```python
import numpy as np
rng=np.random.default_rng(5)
# broad state samples
S_tg=[(e,t) for e in range(20) for t in range(20,250,23)]
S_tr=[(e,t) for e in range(0,100,4) for t in range(15,200,17)]
def rho_set(Wd, O, S, plant):
    rs=[]
    for e,t in S:
        o=O[e,t]
        Jv_l=local_jac(Wd,o,list(range(35,42)),0.01)[:7]; Ja_l=local_jac(Wd,o,list(range(42,49)),0.1)[:7]
        rs.append(sr(Jv_l,Ja_l,plant)[0])
    rs=np.array(rs); return rs.mean(), np.percentile(rs,90), (rs>1).mean()
print('config            | target states (20 eps): mean p90 frac>1 | train states (25 eps): mean p90 frac>1 | arm drive ratio | premature-close dist>0.1 (target obs)')
rows={}
for c,g in [(1.0,1.0),(1.4,1.0),(1.2,0.5),(1.4,0.6),(1.4,0.5),(1.4,0.4),(1.5,0.4),(1.5,0.5),(1.0,0.5),(1.0,0.4)]:
    Wc=gain_arm(remap_inputs(*lead_map(c,0.0,None)),g)
    a=rho_set(Wc,O_tg,S_tg,P_tg); b=rho_set(Wc,O_trall,S_tr,P_tg)
    Pc=policy_act(Wc,O_tg.reshape(-1,64)).reshape(20,500,8)
    cv_=curve(O_tg,Pc,mtg)[3:]
    drive=np.abs(Pc[:,:300,:7]).mean()/mag0
    print(f'c={c:.1f} g={g:.1f}     | {a[0]:.2f} {a[1]:.2f} {a[2]:.2f}  | {b[0]:.2f} {b[1]:.2f} {b[2]:.2f}  | {drive:.2f} | {cv_}')
```