HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy reads the gripper only through finger 2, so when the weak handle-side finger 1 is blocked by the lever it reads "open" and keeps pushing the hand in (+33 to +38 mm local y, negative z), which pins the finger. Reading the handle-side finger (α = 1) turns these pushes into the push pattern seen at the recorded escapes.

The 3-D push comparison favours α = 1. The original episode 7 escape happened with a mean push of about [-17, +9, +7] mm. With α = 1 every pinned jam moves into or beyond that regime: episode 7 [-27, -26, +19], episode 16 [-24, +10, +2], episode 5 [-22, +21, -1], each with y roughly halved or reversed and z no longer pushing up. With α = 0.5, episodes 5 and 16 stay close to their jam pushes (+33 and +25 mm, z negative). Episode 9 is different: the original policy was already commanding almost no y push (-2 mm), yet it stayed stuck for about 250 steps. So its jam isn't pinning by the push alone. I'll trace target episode 9 in the gripper frame, with commanded push and finger positions, to understand that mechanism. If it is a hover of the kind seen in the training failures, the finger fix won't address it, and I'll note it as a residual failure mode outside the environment change.

```python
def trace_push(Ob,Ac,e,ts):
    c=cmd_local_batch(Ob[e,ts],Ac[e,ts])
    for k,t in enumerate(ts):
        l,_=to_local(Ob,e,t)
        print(f'  t{t:3d} push[{c[k,0]:+4.0f},{c[k,1]:+4.0f},{c[k,2]:+4.0f}] loc[{l[0]:+.3f},{l[1]:+.3f},{l[2]:+.3f}] q1 {Ob[e,t,60]:.3f} q2 {Ob[e,t,61]:+.3f} a7 {Ac[e,t,7]:+.2f} hq {Ob[e,t,13]:+.2f}')
trace_push(Ot,At,9,list(range(28,60,3))+list(range(60,300,20)))
```