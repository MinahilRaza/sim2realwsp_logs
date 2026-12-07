HYPOTHESIS: the policy's gripper decision relies heavily on joint velocity/acceleration patterns as a cue for "the descent is finishing"; in the target the arm's 2-step delay and lower stiffness produce different velocity/acceleration signatures at the same height, so the policy commits to closing 4–7 cm too high (and the slower, lagging hand does not catch up during finger closure), toppling or mis-gripping the carton.

The joint traces show the target arm reaching only ~0.11 rad/s where training reaches 0.16, and the policy in both environments flips joint commands near the goal (training actually flips more), so pure oscillation is not what distinguishes the target; what differs is where the close commitment happens (d_z 0.09–0.12 m in the four non-grasping target episodes vs 0.055 in training). To localise the cause, I will take the early-commit episodes (2, 10, 15, 16) at their target commit step, and attribute pre7(target obs) − pre7(training obs at the same step) to input groups by swapping each group from the training observation into the target observation (and vice versa). If swapping joint_vel/joint_acc alone removes most of the difference (drives pre7 negative, i.e. "stay open"), the velocity/acceleration pathway is the causal channel of the premature close; if the relative-position inputs dominate instead, the hand position itself is the issue.

```python
def pre7_x(x):
    h0=np.tanh(x@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); return (h1@W['W2'].T+W['b2'])[...,7]
groups=list(OBS_FIELDS.keys())
print('ep  t | pre7 tgt  pre7 trn | swap group tgt<-trn:', ' '.join(g[:8] for g in groups))
tot={g:[] for g in groups}
for e,t in [(2,48),(10,50),(15,55),(16,56),(2,45),(10,46),(15,52),(16,52),(5,100),(9,78)]:
    xt=normalize(tg['obs'][e,t]); xr=normalize(tr['obs'][e,t])
    pt=pre7_x(xt); pr=pre7_x(xr)
    vals=[]
    for g in groups:
        xs=xt.copy(); xs[OBS_FIELDS[g]]=xr[OBS_FIELDS[g]]; vals.append(pre7_x(xs)-pt); tot[g].append(pre7_x(xs)-pt)
    dz_t=tg['obs'][e,t,ep_pos][2]-tg['obs'][e,t,mp][2]; dz_r=tr['obs'][e,t,ep_pos][2]-tr['obs'][e,t,mp][2]
    print(f'{e:2d} {t:3d} | {pt:+5.2f} ({dz_t:.3f}) {pr:+5.2f} ({dz_r:.3f}) |', ' '.join(f'{v:+6.2f}' for v in vals))
print('mean effect of swapping each group:', {g[:10]:round(float(np.mean(v)),2) for g,v in tot.items()})
# and the reverse: start from training obs, insert target group
print('reverse (trn <- tgt group):')
tot2={g:[] for g in groups}
for e,t in [(2,48),(10,50),(15,55),(16,56),(2,45),(10,46),(15,52),(16,52),(5,100),(9,78)]:
    xt=normalize(tg['obs'][e,t]); xr=normalize(tr['obs'][e,t]); pr=pre7_x(xr); vals=[]
    for g in groups:
        xs=xr.copy(); xs[OBS_FIELDS[g]]=xt[OBS_FIELDS[g]]; vals.append(pre7_x(xs)-pr); tot2[g].append(pre7_x(xs)-pr)
    print(f'{e:2d} {t:3d} |', ' '.join(f'{v:+6.2f}' for v in vals))
print('mean:', {g[:10]:round(float(np.mean(v)),2) for g,v in tot2.items()})
```