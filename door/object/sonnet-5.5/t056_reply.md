HYPOTHESIS: A weak push at turn and hold is the main failure, but the later pull-and-hold phase is a second, separate weak point. Of the four target episodes that turned the handle fully, only two opened the door; episode 0 jammed at handle 1.15 and hinge 0.16, and in episode 7 the handle sprang back to 0.1 while the hinge was 0.18-0.28.

The comparison clearly favours the rank-1 engagement-gated edit. It gives the highest clipped push in the stalled target episodes (0.78, against 0.35-0.48 for the alternatives) with 5-10x less change in reach-phase actions (0.019 against 0.09-0.26). Global arm gain and unit scaling both disturb the reach phase substantially, and the clip limits their effect. All 17 stalled target episodes rise from a per-episode turn-phase push of 0.14-0.45 to 0.69-1.07. I saved this as the provisional edit in /work/best_1, but the 50% (2 of 4) conversion among full-turn episodes means turning alone may not be enough. In episodes 0 and 7 the policy's action after the turn looks like a static equilibrium (hinge 0.16 or 0.18 for hundreds of steps). I'll look at how those four episodes differ in the pull phase: the push and pull strengths, the engagement coordinate, the distance, and what the current edit would do to the actions in those exact states. That will show whether a second term specific to pull is warranted.

```python
import numpy as np, pandas as pd
np.set_printoptions(linewidth=220, suppress=True, precision=3)
pull_n = pull_ref/np.dot(pull_ref,pull_ref)
o_tg_orig = out_of(W2o,b2o,O_tg); o_tg_new = out_of(W2c,b2c,O_tg)
sp_all=(H1_tg-hr)@v_unit
for e,(t_a,t_b) in {0:(150,500),7:(150,320),1:(150,300),19:(150,300)}.items():
    print(f'--- TG ep {e} succ={int(tg["success"][e])}')
    for t in range(t_a, t_b, max((t_b-t_a)//8,1)):
        a0=np.clip(o_tg_orig[e,t,:7],-1,1); a1=np.clip(o_tg_new[e,t,:7],-1,1)
        print(f't={t:3d} hq={abs(O_tg[e,t,13]):.2f} hinge={O_tg[e,t,6]:.3f} dist={d_tg[e,t]:.3f} proj={sp_all[e,t]:5.1f} | S_turn orig {a0@rn:5.2f} new {a1@rn:5.2f} | S_pull orig {a0@pull_n:5.2f} new {a1@pull_n:5.2f} | |a| orig {np.abs(a0).mean():.2f} new {np.abs(a1).mean():.2f} | grip {o_tg_orig[e,t,7]:.2f}')
# What does the pull-phase policy do in TR at hinge 0.02-0.3 vs the same in TG: S_pull distribution
for tag,O,o_,M in [('TR',O_tr,out_of(W2o,b2o,O_tr),Mtr),('TG',O_tg,o_tg_orig,Mtg)]:
    m=M['pull']&(O[...,6]<0.3)
    a=np.clip(o_[...,:7],-1,1)@pull_n
    print(tag,'pull-phase (hinge .02-.3) S_pull mean', a[m].mean().round(2), ' frac<0.4', (a[m]<0.4).mean().round(2), ' n', int(m.sum()))
# coordinate of pull relative to turn: cosine of mean pull vs turn directions
print('cos(turn_ref, pull_ref)', (ref_turn@pull_ref/np.linalg.norm(ref_turn)/np.linalg.norm(pull_ref)).round(3))
```