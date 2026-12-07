HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's close fires at plunge onset (velocity state) and its own dependence on the hand-to-carton height (rel z) is ~14× too weak to delay the close until the fingers are below the shorter carton's top, so the fingers touch the edge; the fix must make the close wait until rel z (hand height above the carton centre) is small enough.

The grip output is carried by many "grasp-state" units that stay active during hold, so no small subset can be rescaled to delay only the plunge-time close; and a global grip bias would open the gripper during carry. The physically right rule is "close only once the grip site is within ~4.5 cm above the carton centre", which adapts to carton height; the policy has this dependence but weakly (−0.15 pre-clip per 1.85 cm). I now measure how strong the policy's own rel-z veto is by shifting the perceived rel z on target and training plunge observations (steps tc…tc+8) by +2…+10 cm and recording the grip pre-clip and the plunge joint commands, and check what the same shifts do to the hold/carry and place-phase grip outputs — to decide between amplifying the policy's own rel-z pathway (if a moderate shift/gain suffices with benign side effects) and a dedicated comparator unit.

```python
tc_tg = {int(r[0]): int(r[1]) for r in rec_tg}
def grab(D, tcs, lo, hi):
    return np.concatenate([D['obs'][e, tcs[e]+lo:tcs[e]+hi] for e in tcs])
P_tg = grab(TG, tc_tg, 0, 9); P_tr = grab(TR, tc_of, 0, 9)
def grip_and_joints(Oin, shift):
    Op = Oin.copy(); Op[:,2] += shift
    _,_,_,_,_,out_ = policy_forward(W, Op)
    return out_
print('shift(cm) | TARGET plunge: grip pre pct10/50/90, frac a7>0, mean clipped j2, j4, j6 | TRAIN plunge same | HOLD grip pct10/50 frac>0 | PLACE-release grip pct50/90')
Hold_obs = np.concatenate([TR['obs'][e][np.where(TR['phases'][e][:,1] & (np.arange(500) > TR['phase_first_step'][e][1]+8) & (~TR['phases'][e][:,4]))[0]] for e in range(0,100,3)])
Place_obs = np.concatenate([TR['obs'][e][np.where(TR['phases'][e][:,4] & ~TR['phases'][e][:,1])[0][:30]] for e in range(0,100,3)])
for sh in [0, 0.02, 0.04, 0.06, 0.08, 0.10]:
    o1 = grip_and_joints(P_tg, sh); o2 = grip_and_joints(P_tr, sh); o3 = grip_and_joints(Hold_obs, sh); o4 = grip_and_joints(Place_obs, sh)
    c1 = np.clip(o1,-1,1); c2 = np.clip(o2,-1,1)
    print(f'{sh*100:4.0f} | {np.percentile(o1[:,7],[10,50,90]).round(2)} {(o1[:,7]>0).mean():.2f} j2 {c1[:,1].mean():+.2f} j4 {c1[:,3].mean():+.2f} j6 {c1[:,5].mean():+.2f} | {np.percentile(o2[:,7],[10,50,90]).round(2)} {(o2[:,7]>0).mean():.2f} j2 {c2[:,1].mean():+.2f} j4 {c2[:,3].mean():+.2f} j6 {c2[:,5].mean():+.2f} | {np.percentile(o3[:,7],[10,50]).round(2)} {(o3[:,7]>0).mean():.3f} | {np.percentile(o4[:,7],[50,90]).round(2)}')
```