HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward approach lands the open gripper on the taller pot structure before it is over its grasp corner, and the arm jams there. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

The training data gives only partial support for my crude rim metric. Training approaches with low rim clearance (<2.5 cm) grasp later and succeed somewhat less often (75% and 70% vs 81–100%), but they rarely jam outright the way target approaches do (8/10 target failures never get grasp0). So the obstacle geometry I assumed is probably incomplete. To learn which situations still grasp in the target, I'll relate each target episode's outcome per arm (first grasp step, never/late) to the pot yaw and pot position, which set the angle at which each gripper meets its handle, and compare with training. A strong yaw dependence (e.g. jams only when the handle faces the robot squarely) would show which part of the handle/rim the fingers hit, and which approach change would avoid it.

```python
def yaw_deg(O):
    x,y,z,w = O[...,3],O[...,4],O[...,5],O[...,6]
    return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
yt = yaw_deg(To[:,0]); yr = yaw_deg(Otr[:,0])
pf_t = tg['phase_first_step']
print('target: seed, yaw0, pot xy (cm), grasp0, grasp1, success')
order = np.argsort(yt)
for e in order:
    print(tseeds[e], yt[e].round(1), (To[e,0,0:2]*100).round(1), pf_t[e,2], pf_t[e,3], S[e])
# training: grasp delay vs yaw
g0 = pfs[:,2]; g1 = pfs[:,3]
for lo_,hi_ in [(-200,-60),(-60,-30),(-30,0),(0,30),(30,60),(60,200)]:
    m = (yr>=lo_)&(yr<hi_)
    if m.sum(): print('train yaw', (lo_,hi_), 'n', m.sum(), 'median g0', np.median(np.where(g0[m]<0,999,g0[m])), 'g1', np.median(np.where(g1[m]<0,999,g1[m])), 'succ', tr['success'][m].mean().round(2))
```