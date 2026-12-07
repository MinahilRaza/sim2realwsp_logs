HYPOTHESIS: the early closing in some target episodes is driven by more than the +3.5 mm cube-height shift. After the correction the probability of positive a_grip at 2.5-3.5 cm above the cube centre is still 0.17-0.19 (the training value is 0.03-0.07).

The payload edit is sized: κ = 1.0 gives a commanded vertical shift of +3.0 mm/step (equilibrium rise about 4.9 mm) and κ = 1.5 gives +4.6 mm/step (about 7.4 mm). Both are effective after clipping and use gate values of about 0.95. The cube-height correction works as an exact input shift but only partly removes the excess early closing. Before saving anything, I'll look at what the policy sees in the early-closing target episodes (2, 6, 16, 18) just before the first positive a_grip, next to the matched training episodes.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def show_close(e, lo, hi):
    print(f'=== ep {e}')
    print('t | TR: d_ctr(g2c z) xy-dist eefz |qd| a_grip | TG: d_ctr xy-dist eefz |qd| a_grip a_grip(E1)')
    aE1 = policy_act(W_E1, o_tg[e])[:,7]
    for t in range(lo,hi,2):
        print(t,'| %.3f %.3f %.4f %.3f %+.2f | %.3f %.3f %.4f %.3f %+.2f %+.2f'%(
          -o_tr[e,t,9], np.hypot(o_tr[e,t,7],o_tr[e,t,8]), o_tr[e,t,47], np.abs(o_tr[e,t,31:38]).mean(), a_tr[e,t,7],
          -o_tg[e,t,9], np.hypot(o_tg[e,t,7],o_tg[e,t,8]), o_tg[e,t,47], np.abs(o_tg[e,t,31:38]).mean(), a_tg[e,t,7], aE1[t]))
show_close(6, 56, 90)
show_close(18, 60, 100)
```