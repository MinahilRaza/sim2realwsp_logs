HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy runs the gripper as a fast feedback regulator, driving the gap towards a set point g* that falls from fully open to "close fully" during the last ~10-15 steps of the approach, and lifts on its own schedule. The rate-limited target fingers cannot follow the falling set point, so the gap is still too wide at lift time, and the same lag delays the release.

Run 19 shows a7 is a strong function of the gap input during the approach: at a fixed state it commands close when the gap is wider than g* and open when narrower. For example, seed 9 step 61 gives a7 +1 at gap 0.08, +0.99 at 0.05 and -0.65 at 0.03. g* drops from ~0.075 to "always close" over the last ~10-15 steps. In training the fast fingers track g* within a step or two, hence the 70% flicker. In the target the fingers are rate-limited and fall behind. g* is not a clean function of one geometric quantity (the bottom height differs between episodes), so I need to know which inputs set it. I'll apply the field-swap test to the gripper command and to the arm's lift: swap each observation field from the grasp-onset step into the state 6 steps earlier, over all training grasps. Fields that move a7 toward "close" are what the policy uses to time the close. If they are joint velocities or acceleration (the hand decelerating at the bottom) rather than relative position, an anticipation shift would act on them.

```python
agg={n:[] for n in ['pre','post']+list(OBS_FIELDS)}
agg_gapfixed={n:[] for n in ['pre','post']+list(OBS_FIELDS)}
for k in range(100):
    g=grasp_on[k]
    if g<10: continue
    o_pre=tr['obs'][k,g-6].copy(); o_post=tr['obs'][k,g].copy()
    # fix gripper state to the pre state for both, so we see what drives g* (not the gap feedback)
    for store,fix in [(agg,False),(agg_gapfixed,True)]:
        op=o_post.copy()
        if fix: op[60:64]=o_pre[60:64]
        store['pre'].append(policy_act(W,o_pre[None])[0,7]); store['post'].append(policy_act(W,op[None])[0,7])
        for n,sl in OBS_FIELDS.items():
            o=o_pre.copy(); o[sl]=op[sl]; store[n].append(policy_act(W,o[None])[0,7])
print('a7: swap one field from grasp onset into onset-6 (mean over train grasps); second column: with gripper state held at onset-6 values')
for n in agg: print(f'  {n:18s} {np.mean(agg[n]):+.2f}   {np.mean(agg_gapfixed[n]):+.2f}')
```