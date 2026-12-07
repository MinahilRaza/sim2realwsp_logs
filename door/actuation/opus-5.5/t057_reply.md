HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. The shoulder (joint 1), which provides most of the turning force, is saturated, so the handle turns 2–3 times slower, while the lightly loaded joints (0, 2, 5) slow only about 0.7 times. Their posture therefore runs ahead of the handle, and the policy, reading posture as turning progress, starts its pull phase (a1 toward 0) before the latch is released.

The turn-rate model changed my view of the gain fix. Rates are 0.014 rad/step in training and 0.0045 in target. A model based only on applied joint drive (kp·clip(a)) fits target well (R² 0.84) and explains the gap between environments (predicted 0.0139 vs 0.0047). The drive comes mostly from joint 1, and joint 2 works against the turn.

But the candidate edits barely raise the predicted rate (0.0046 to 0.0052). Joint 1 is either saturated or near zero in these states, so no gain can restore its torque, and many target states are stall states where a1 is already low.

Combining this with the posture lead (about 1.45 times training joint motion per handle radian in failures) suggests the breakdown described in the hypothesis. To confirm, I will find the onset of the a1 drop in each failing episode. At that point I measure the posture lead along the turning path in handle-equivalent radians and swap single joint positions and eef_quat back to their values in the matched training state. If restoring q0/q1/q5 or the orientation brings a1 back near +1 at onset, the stall is a phase misread caused by posture lead, and the fix must reduce that lead rather than just add gain.

```python
# turning-path direction in joint space (train): dq/dhq
dirs=[]
for e in [e for e in range(100) if S_tr[e]]:
    ta=first(O_tr[e,:,13]>0.3); tb=first(O_tr[e,:,13]>1.0); dirs.append((O_tr[e,tb,14:21]-O_tr[e,ta,14:21])/(O_tr[e,tb,13]-O_tr[e,ta,13]))
vpath = np.mean(dirs,0); print('train dq/dhq', np.round(vpath,3))
def lead(qd): return qd@vpath/(vpath@vpath)   # handle-equivalent rad of posture lead
ons = {}
print('ep  t_on  hq_on  lead(rad)  a_orig@on(a0,a1,a5)  | a1 after swapping: q0 q1 q2 q3 q5 all-q quat all-q+quat')
for e in fails:
    a1 = A_tg[e,:,1]; hq = O_tg[e,:,13]
    sm = np.convolve(a1, np.ones(8)/8, mode='same')
    cand = np.where((sm < 0.6) & (hq > 0.8))[0]; t_on = int(cand[0]) if len(cand) else -1
    ons[e]=t_on
    o = O_tg[e, t_on-2:t_on+3]
    tref = int(np.argmin(np.abs(O_tr[e,:200,13]-o[:,13].mean()))); ref = O_tr[e, tref]
    ld = lead(o[:,14:21].mean(0) - ref[14:21])
    base = policy_act(Wo, o).mean(0)
    outs=[]
    for js in [[0],[1],[2],[3],[5],list(range(7))]:
        oo = o.copy()
        for j in js: oo[:,14+j] = ref[14+j]; oo[:,21+j]=ref[21+j]; oo[:,28+j]=ref[28+j]
        outs.append(policy_act(Wo, oo)[:,1].mean())
    oo = o.copy(); oo[:,52:60] = ref[52:60]; outs.append(policy_act(Wo, oo)[:,1].mean())
    oo[:,14:35] = ref[14:35]; outs.append(policy_act(Wo, oo)[:,1].mean())
    print(f'{e:2d} {t_on:4d}  {o[:,13].mean():.2f}   {ld:+.2f}     {np.round(base[[0,1,5]],2)} |', np.round(outs,2))
# posture lead vs hq across all target eps and train, at hq=0.9
for name,O,eps in [('train',O_tr,[e for e in range(20) if S_tr[e]]),('tg succ',O_tg,succ),('tg fail',O_tg,fails)]:
    L=[]
    for e in eps:
        t = first(O[e,:,13]>0.9); tr_t = first(O_tr[e,:,13]>0.9)
        if t>=0 and tr_t>=0: L.append(lead(O[e,t,14:21]-O_tr[e,tr_t,14:21]))
    print(name, 'posture lead at hq=0.9 (rad of handle):', np.round(np.mean(L),3), np.round(L,2))
```