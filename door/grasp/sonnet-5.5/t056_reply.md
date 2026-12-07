HYPOTHESIS: the target's gripper responds differently when the command reverses sign, for example with direction-dependent behaviour, so the first mismatch appears at t=2 only in episodes where a7 flips from closing to opening.

The arm's response per unit command is the same in free space, contact and pull phases (DC gain 0.12 vs 0.12; 0.19 vs 0.15 with noisy joint 2; −0.03 vs −0.04), and action saturation is the same, so extra arm load or a weaker arm is not the story. The earliest divergence is in the gripper (q0 differs by about 1e-4 at t=2, while arm joints differ by only about 1e-6), and it does not appear at t=1. Step 0→1 has the same closing command in both environments, and step 1→2 is the first one in which a7 can reverse sign. I'll tabulate, per episode, the difference in finger positions at t=2..6 against sign(a7) at t=0, 1, 2. If the mismatch appears only when the command flips, the target's gripper has a direction-dependent response, which would also explain the asymmetry of finger 0 when opening.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=5, suppress=True)
print('ep | sign a7 t=0..5 (target) | dq0(t=2..6) target-train (1e-4) | dq1(t=2..6)')
for e in range(20):
    s=np.sign(A_tg[e,:6,7]).astype(int)
    d0=(O_tg[e,2:7,60]-O_tr[e,2:7,60])*1e4; d1=(O_tg[e,2:7,61]-O_tr[e,2:7,61])*1e4
    same=np.all(np.sign(A_tg[e,:6,7])==np.sign(A_tr[e,:6,7]))
    print('%2d'%e, s, 'same-signs' if same else 'DIFF-signs', d0.round(2), d1.round(2))
# only episodes where the sign sequence a7(0..6) is identical in train and target: pure physics difference
same_eps=[e for e in range(20) if np.all(np.sign(A_tg[e,:7,7])==np.sign(A_tr[e,:7,7]))]
print('eps with identical sign sequence t=0..6:',same_eps)
# group by pattern of first 3 signs
from collections import defaultdict
g=defaultdict(list)
for e in same_eps: g[tuple(np.sign(A_tg[e,:4,7]).astype(int))].append(e)
for k,v in g.items():
    d0=np.array([(O_tg[e,2:8,60]-O_tr[e,2:8,60])*1e4 for e in v]); d1=np.array([(O_tg[e,2:8,61]-O_tr[e,2:8,61])*1e4 for e in v])
    print('pattern',k,'eps',v,'mean dq0(t=2..7)e-4',d0.mean(0).round(2),' mean dq1',d1.mean(0).round(2))
# raw values at t=0..4 for a flipping and a non-flipping episode
for e in same_eps[:4]:
    print('ep',e,'signs',np.sign(A_tg[e,:6,7]).astype(int))
    print('   q0 tgt',O_tg[e,:6,60],'\n   q0 trn',O_tr[e,:6,60]); print('   v0 tgt',O_tg[e,:6,62],'\n   v0 trn',O_tr[e,:6,62])
```