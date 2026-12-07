HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's gripper-close decision is almost independent of perceived hand height or carton height (perceived shifts of −5 to +8 cm change the close pre-activation by under 0.3, against swings of ±2 between steps). The decision is instead driven by other state features that evolve the same way in both environments (arm deceleration, gripper feedback or alignment), so the close happens at the training height regardless of the shorter carton.

This refutes fix A as a fix for the close timing: perceiving the hand higher mainly speeds up descent (vz −3.5 → −4.1 mm/step at +3.6 cm) but does not postpone closing. I need to find which inputs actually drive the gripper output during approach. I will do a swap attribution on the premature-close sequences. For each input group, I replace its value at the "about to close" frame (t96–98) with its value from the earlier "still open" frame (t92) and measure the drop in gripper pre-activation, and I repeat this on matched training frames. The group or groups that account for most of the rise identify the close pathway. If joint velocities or accelerations dominate, the close is triggered by the arm slowing at its approach set-point.

```python
groups={k:s for k,s in OBS_FIELDS.items()}
def swap_attr(o_late, o_early):
    base=pre_grip(o_late[None])[0]; early=pre_grip(o_early[None])[0]; res={}
    for k,s in groups.items():
        o=o_late.copy(); o[s]=o_early[s]; res[k]=pre_grip(o[None])[0]-base
    return base,early,res
pairs=[(1,92,98),(4,90,96),(35,88,94),(1,93,97),(35,89,95)]
tab={}
for s,te,tl in pairs:
    i=list(seeds_tg).index(s)
    b,e,res=swap_attr(To[i,tl],To[i,te]); tab[f'tg{s}:{te}->{tl}']=res
    print(f'TG seed {s} early t{te} {e:+.2f} late t{tl} {b:+.2f}')
for s,te,tl in [(1,92,99),(8,48,55),(10,52,60),(6,66,74)]:
    b,e,res=swap_attr(Oo[s,tl],Oo[s,te]); tab[f'tr{s}:{te}->{tl}']=res
    print(f'TR seed {s} early t{te} {e:+.2f} late t{tl} {b:+.2f}')
print(pd.DataFrame(tab).round(2).to_string())
```