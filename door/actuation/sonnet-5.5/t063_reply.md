The h-bin table shows three things.

- **The push needed peaks at the latch.** Successful target episodes slow to about 0.006–0.007 rad/step at h = 0.9–1.1. They then speed up to 0.010–0.014 at h = 1.1–1.4, so the hardest part is around h ≈ 1.0–1.15, and once past it the door releases.
- **Failures lose j1 before the hump.** Failures reach h = 0.9–1.0 with the arm already further along (q1 0.70 against 0.58–0.60 for successes and train, q0 0.34 against 0.23). Their j1 pre-clip has dropped to 1.09 and then 0.04 at h = 1.0–1.1, against about 1.2 for successes. The margin is thin: failures turn at 0.0053 rad/step at h = 0.9–1.0, against 0.0061–0.0071 for marginal successes.
- **The weak frames are exactly where gain helps.** Gain compensation raises output where j1 is unsaturated. The critical frames (t ≈ 212–244 in ep 2) have j1 = 0.87 → 0.64 → 0.47, and ×1.75 pushes them to ≈1.0 for a few more tens of steps, the stretch just before the hump.

I'll turn the controller change into a gain edit on joints 0–6 (the kp′/kp fits give j0 0.59, j1 0.52, j4 0.56, j5 0.68, j6 0.54; the gain is the inverse, ≈1.75 overall). First I'll cross-check the gain against free-space start-up velocities in matched episodes, including j2 and j3, which were unidentified. Then I'll compute, for several g, what the clipped j1 push becomes in the critical frames of failing episodes, and what happens to the approach and pull phases.

```python
# (1) free-space start-up: mean joint velocity over t in [8,25], matched eps 0..19 (same initial state, mostly saturated actions)
vt = tg['obs'][:, 8:26, 35:42].mean((0,1)); vr = tr['obs'][:20, 8:26, 35:42].mean((0,1))
print('mean dq t8-25 target', np.round(vt,3), ' train', np.round(vr,3))
print('ratio target/train  ', np.round(vt/np.where(np.abs(vr)>1e-3, vr, np.nan),2))
ar = tr['actions'][:20, 8:26, :7].mean((0,1)); at_ = tg['actions'][:, 6:24, :7].mean((0,1))
print('mean action train', np.round(ar,2), ' target(delay-2 aligned)', np.round(at_,2))

# (2) critical frames in failing target eps: h in [1.0,1.15] before the plateau onset
crit = []
for e in fail_t:
    o = tg['obs'][e]; h = o[:,13]
    t_stop = np.argmax(h > h[-1]-0.02)
    idx = [t for t in range(t_stop+10) if 0.95 <= h[t] <= 1.15 and np.linalg.norm(o[t,10:13])<0.05]
    if idx: crit.append(o[idx])
crit = np.concatenate(crit); Pc = np.asarray(policy_forward(Wc, crit)[5])
print('\ncritical frames (failing eps, h in [0.95,1.15] up to plateau+10):', len(crit))
for g in [1.0, 1.4, 1.75, 2.2, 3.0]:
    cj = np.clip(g*Pc[:,:7], -1, 1)
    print(f' g={g:.2f}: mean clipped a j0..j6 {np.round(cj.mean(0),2)}   frac j1==1: {(cj[:,1]>=0.999).mean():.2f}')
# same for the target successes in the same h window, original policy
cs = []
for e in succ_t:
    o = tg['obs'][e]; idx = [t for t in range(500) if 0.95 <= o[t,13] <= 1.15 and np.linalg.norm(o[t,10:13])<0.05 and o[t,6] < 0.1]
    if idx: cs.append(o[idx])
cs = np.concatenate(cs); Ps = np.asarray(policy_forward(Wc, cs)[5])
print(' successes (orig policy):   mean clipped a', np.round(np.clip(Ps[:,:7],-1,1).mean(0),2), 'frac j1==1: %.2f' % (np.clip(Ps[:,1],-1,1)>=0.999).mean())

# (3) how do clipped actions change with g in each phase (target frames, all 20 eps)? phase by h and hinge
Oall = tg['obs'].reshape(-1,64); Pall = np.asarray(policy_forward(Wc, Oall)[5])[:,:7]
ph = np.where(Oall[:,6]>0.1, 3, np.where(Oall[:,13]>0.15, 2, np.where(np.linalg.norm(Oall[:,10:13],axis=1)<0.05, 1, 0)))
names_ph = {0:'approach (d>0.05,h<.15)', 1:'at handle, h<.15', 2:'handle turning/pulling', 3:'door opened (hinge>0.1)'}
for g in [1.4, 1.75, 2.2]:
    d_ = np.abs(np.clip(g*Pall,-1,1)-np.clip(Pall,-1,1)).mean(1)
    print(f'g={g}: mean |delta a| by phase: ' + ', '.join(f'{names_ph[k]}: {d_[ph==k].mean():.3f} (n={int((ph==k).sum())})' for k in range(4)))
```