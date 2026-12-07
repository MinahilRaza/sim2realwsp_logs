HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early, toppling or missing the carton) and also releases too early along the carry arc (smaller hand yaw, carton 2–3 cm further in +x), making the marginal placement fail.

The carry traces show the carton path is the same in both environments (moving roughly (−0.4, +0.7) cm/step at release), but the target releases earlier along the arc: hand yaw at release 74–79° versus a training median of 81° (p10–p90 72–90°), so the carton is let go 2–3 cm further in +x and y, right at the compartment's x = 0.10 edge. Since the release decision, like the grasp, appears to be timed partly by velocity, the slower target motion plausibly triggers it early — the same mechanism as the premature grasp. I will test this on the recorded target carry states: compute where the edited policy would first command a7 < 0 after the lift (step, hand position, yaw) versus the original, and check against the training release yaw/x distribution; I will also quantify velocity's role in the release decision by swap attribution on the target release states. If the edited release moves later along the arc toward the training yaw (~81°) and x ≈ 0.08, the single rescale also fixes the placement drift; if not, the release drift has a different cause.

```python
print('ep | orig release t, carton x,y, yaw | edited release t (recorded states), hand x,y, yaw | steps later')
rel_shift=[]
for _,r in dtg.iterrows():
    e=int(r.ep); t0=int(r.t); o=tg['obs'][e]; fs=tg['phase_first_step'][e]
    a7e = a_tg_e[e,:,7]; tl=fs[2]
    idx=[t for t in range(tl,499) if a7e[t]<0 and tg['phases'][e,t-1,1]]
    te = idx[0] if idx else -1
    # position of hand at te, carton position extrapolated = hand - offset at t0
    off = o[t0,49:52]-o[t0,7:10]
    if te>=0:
        mx_e = o[te,49]-off[0]; my_e = o[te,50]-off[1]
        print(f'{e:2d} | {t0:3d} ({o[t0,7]:+.3f},{o[t0,8]:+.3f}) yaw {np.degrees(yaw_site(o[t0])):+5.1f} | {te:3d} ({mx_e:+.3f},{my_e:+.3f}) yaw {np.degrees(yaw_site(o[te])):+5.1f} | {te-t0:+d}')
        rel_shift.append(te-t0)
print('release shift on target recorded states: ', rel_shift)
# swap attribution at target release states: which groups push a7 negative (release) vs training carry states where a7>0 (holding, before release)
hold_pool = tr['obs'][(lab_tr==2)&(a_tr_o[:,:,7]>0)]
print('train carry-hold pool', len(hold_pool))
def nearest_hold(o, n=20):
    key = np.r_[o[49:52], o[14:21]]; pk = np.c_[hold_pool[:,49:52], hold_pool[:,14:21]]
    d = np.linalg.norm((pk-key)/np.r_[[0.02]*3,[0.05]*7],axis=1); return hold_pool[np.argsort(d)[:n]]
agg = {g:[] for g in groups}; base=[]
for _,r in dtg.iterrows():
    e=int(r.ep); t0=int(r.t); o=tg['obs'][e,t0]; P=nearest_hold(o)
    b = pre7(Wo,o)[0]; base.append((b, pre7(W,o)[0], pre7(Wo,P).mean()))
    for g,s in groups.items():
        oo=np.repeat(o[None],len(P),0); oo[:,s]=P[:,s]; agg[g].append(pre7(Wo,oo).mean()-b)
print('target release states: pre7 orig mean %.2f, edited %.2f, matched train hold pool %.2f'%tuple(np.mean(base,0)))
print('mean change in pre7 when swapping group with hold-pool values (positive = would keep holding):')
for g in groups: print(f'  {g:14s} {np.mean(agg[g]):+.2f}')
```