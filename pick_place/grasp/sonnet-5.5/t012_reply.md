HYPOTHESIS: The target gripper is ~2.5x slower. The policy's lift onset is triggered mainly by arm/carton geometry (the hand reaching its grasp depth), timed so that training-speed fingers have already closed, so the slow target fingers are still open when the lift starts. Finger velocity modulates the lift but is not its main trigger.

Rescaling the gripper_qvel input by k = 2-3 did not stop the premature lift in seed 9. The joint-1 action still flips from +1 to -1 at step 70 for every k, and the vertical proxy only drops from ~5 to ~2.5 mm/step. Reading qvel "correctly" is not enough by itself. I need to find which inputs flip the lift decision between step 68 (descending) and step 70 (lifting). I'll swap each observation field group from step 70 into the step-68 observation, and the reverse, and record the joint-1 action and z proxy. I'll do this in target seed 9 and, for generality, at the 61 training lift onsets (onset step vs 2 steps earlier). A field whose swap alone flips the decision is the trigger.

```python
def field_swap(o_pre, o_post, Wt):
    base_pre = policy_act(Wt, o_pre[None])[0]; base_post = policy_act(Wt, o_post[None])[0]
    out={'pre':(round(float(base_pre[1]),2), round(float(zcmd(base_pre)*1000),2)), 'post':(round(float(base_post[1]),2), round(float(zcmd(base_post)*1000),2))}
    for n,sl in OBS_FIELDS.items():
        o=o_pre.copy(); o[sl]=o_post[sl]; a=policy_act(Wt,o[None])[0]
        out[n]=(round(float(a[1]),2), round(float(zcmd(a)*1000),2))
    return out
r=field_swap(obs_t[e,68], obs_t[e,70], W)
print('target seed9 68<-70 swaps (a1, zmm):'); [print('  ',k,v) for k,v in r.items()]
# training onsets aggregated: pre = onset-2, post = onset
agg={n:[] for n in ['pre','post']+list(OBS_FIELDS)}
for k,t,g in ons:
    r=field_swap(tr['obs'][k,t-2], tr['obs'][k,t], W)
    for n in agg: agg[n].append(r[n][1])
print('train onsets: mean zproxy (mm/step) when swapping one field from onset into onset-2:')
for n in agg: print('  ',n, round(float(np.mean(agg[n])),2))
```