HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's close commit is almost fixed in time and height; in some episodes the lower carton pushes the grip decision to its boundary. There the policy "chatters" (alternating close and open-plus-plunge steps), descends about 4 cm, and commits in the body (success). Where the commit is not disturbed, it commits at the training height and pinches the gable top or knocks the carton (failure).

All 8 traced target successes show the same pattern after the first close attempt. The grip action alternates sign almost every step, with strong downward plunges (−30 to −54 mm/step commanded) on the open steps and near-zero vertical command on the close steps. The hand ratchets down until a sustained commit at a remarkably consistent 0.889-0.905 m. Training approaches are smooth, without this chatter, so it is a target-specific closed-loop effect. Something in the observation ends the chatter at the right height, and it is worth knowing what. I'll compare key inputs (milk_to_eef_pos in the gripper frame, hand height, joint-2 velocity, finger opening) and the grip pre-activation decomposition at three sets of states. These are training commits, target-success sustained commits and target-failure commits, all against their preceding 6 steps. If the sustained commit coincides with a specific relative-position value (e.g. the gripper-frame x/z offset matching training), that input is the feedback the network already uses, and the fix should strengthen it.

```python
def commit_states(d, eps, top):
    R=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]; k=commit_idx(a[:,7])
        R.append(np.r_[o[k,0:3], o[k,51]-o[5,9]-top, o[k,51]-o[5,9], o[k,36], o[k,60]-o[k,61], np.linalg.norm(o[k,49:51]-o[k,7:9]), k])
    return np.array(R)
cs_tr=commit_states(tr, range(100), 0.081)
succ=[i for i in range(20) if tg['success'][i]]; fail=[i for i in range(20) if not tg['success'][i]]
cs_ts=commit_states(tg, succ, 0.0624); cs_tf=commit_states(tg, fail, 0.0624)
hdr=['m2e_x','m2e_y','m2e_z','h_above_top','h_above_ctr','jv1','open','dxy','step']
for nm,c in [('train',cs_tr),('tg succ',cs_ts),('tg fail',cs_tf)]:
    print(f'{nm:8s}', ' '.join(f'{h}:{np.median(c[:,j]):+.4f}' for j,h in enumerate(hdr)))
print('train sd ', ' '.join(f'{h}:{np.std(cs_tr[:,j]):.4f}' for j,h in enumerate(hdr)))
```