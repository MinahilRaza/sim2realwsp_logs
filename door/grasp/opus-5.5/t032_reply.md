HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). During the approach the policy reads the gripper's opening from finger 2 alone, so a blocked door-side finger 1 is read as "open" and the hand pushes in (about 35 mm commanded offset) and pins it. A finger-reading fix that relieves this push should unjam the approach.

Restricting the substitution to units that are saturated in later phases doesn't work. The 59 units that are inert after the approach carry none of the jam push (+37.4 mm versus +37.3 mm). The finger-2 effect lives in units active in every phase, so I can't gate an input-level fix by phase through saturation. That leaves a global substitution, whose later-phase side effects are more closing and more pulling, or a gated fallback. To choose α by evidence and not by guesswork, I need to know how much push relief actually frees a blocked weak finger in the target. The recorded target escapes provide that (episode 7 at about step 86, episode 16 at about step 49, episode 9 at about step 290). I'll print the commanded push, finger positions and local handle position step by step around each escape. If finger 1 starts opening only once the commanded local-y push drops below some level, that level tells me how strong the substitution has to be.

```python
def esc(e, ts):
    a=At[e,ts]; c=cmd_local_batch(Ot[e,ts],a)
    for k,t in enumerate(ts):
        l,_=to_local(Ot,e,t)
        print(f'  t{t:3d} push[{c[k,0]:+5.0f},{c[k,1]:+5.0f},{c[k,2]:+5.0f}] loc[{l[0]:+.3f},{l[1]:+.3f},{l[2]:+.3f}] q1 {Ot[e,t,60]:.3f} q2 {Ot[e,t,61]:+.3f} a7 {a[k,7]:+.2f}')
print('ep7'); esc(7, list(range(76,96)))
print('ep16'); esc(16, list(range(40,56)))
```