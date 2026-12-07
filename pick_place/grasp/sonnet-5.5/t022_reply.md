HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's grasp timing (close at the bottom of the descent, then a lift carried by a momentum population of ~20+ layer-1 units that flip together) and its release timing assume fast fingers. The slow fingers are still open when the lift starts and still closed when the carton should drop.

Run 21 shows the lift is not a single unit. A broad population of layer-1 units (58, 90, 115, 47, 134, 130, 0, 151, ...) flips together from about -0.85 to +0.85 between onset-6 and onset+3, and the top 12 carry 61% of the change in vertical command. This matches the field-swap result that the switch is carried by joint velocities: the arm's momentum state is the phase variable. A clean edit to "wait for the fingers" would have to bias this whole population, which is an override-type change, so before choosing I want to understand the release side too. I'll run the same field-swap test for the open command at release: which inputs turn a7 from close to open when the carton reaches the compartment (carton position, relative position, joint velocity, or something else)? I'll also measure how saturated a7 is in different phases, which matters for any edit that shifts the gripper command.

```python
agg={n:[] for n in ['pre','post']+list(OBS_FIELDS)}
for k in range(100):
    r=release_info(tr['obs'][k],tr['actions'][k],tr['phases'][k])
    if not r: continue
    t=r['open']; o_pre=tr['obs'][k,t-3].copy(); o_post=tr['obs'][k,t].copy()
    agg['pre'].append(policy_act(W,o_pre[None])[0,7]); agg['post'].append(policy_act(W,o_post[None])[0,7])
    for n,sl in OBS_FIELDS.items():
        o=o_pre.copy(); o[sl]=o_post[sl]; agg[n].append(policy_act(W,o[None])[0,7])
print('release: a7 when swapping one field from open step into open-3 (train mean):')
for n in agg: print(f'  {n:18s} {np.mean(agg[n]):+.2f}')
# a7 pre-clip saturation by phase
pre7 = pre_tr[:,:,7]
for n,m in segs.items(): print(f'{n:20s} a7 pre-clip median {np.median(pre7[m]):+.2f} frac |pre|>1 {(np.abs(pre7[m])>1).mean():.2f}')
```