HYPOTHESIS: The target arm responds to commands with noticeably more phase lag than the training arm, which turns the policy's fine corrections near the goal into a sustained limit cycle that breaks the speed and distance conditions.

The mean late error vectors are nearly the same in both environments (for example goal 2: [0.010, 0.005, -0.043] against [0.011, 0.007, -0.042]), so there is no new bias in sensing or actuation. What differs is an oscillation: late fingertip speed averages 0.2-0.37 m/s with peaks near 1 m/s, against about 0.04 m/s in training. Goal 0 and, marginally, others also carry a static error of about 4-7 cm that already exists in training. Next I will measure the lag from reference to measured joint position in both environments, with a lag scan and a linear response fit per joint, to confirm and size the extra delay.

```python
J = ['sh0','sh1','el0','el1','wr0','wr1']
def log_arr(L, pre, n=6):
    return np.stack([L[f'{pre}[{i}]'].values.astype(float) for i in range(n)],1)
tlogs = []
for L in logs:
    L = L[L.policy_ran==1]
    tlogs.append(dict(des=log_arr(L,'policy_arm_des'), filt=log_arr(L,'arm_ref_desired'), goal=log_arr(L,'arm_ref_goal'),
        ref=log_arr(L,'arm_ref_q'), refv=log_arr(L,'arm_ref_v'), q=log_arr(L,'arm_q',7)[:,:6], qd=log_arr(L,'arm_qd',7)[:,:6],
        sent=log_arr(L,'sent_arm'), sent_t=L.sent_arm_t.values, loop_t=L.loop_t.values, t=L.t.values))
def trdict(i):
    n = tr['length'][i]
    return dict(filt=tr['filtered_goal'][i,:n], ref=tr['reference_q'][i,:n], refv=tr['reference_qd'][i,:n], q=tr['arm_q'][i,:n], qd=tr['arm_qd'][i,:n], goal=tr['reference_goal'][i,:n], pd=tr['pd_target'][i,:n])
trl = [trdict(i) for i in range(100)]
# alignment check: robot arm_q is read at start of step (before the action), training arm_q is at end of step
def aligned(env, key):
    d = trl if env=='tr' else tlogs
    if env=='tr':
        return [x[key] for x in d]
    # target: state is read at start of step k; end-of-step-k state is the reading of step k+1
    if key in ('q','qd'):
        return [x[key][1:] for x in d]
    return [x[key][:-1] for x in d]
def lagfit(env, src, dst='q', lags=range(0,25)):
    X = aligned(env, src); Y = aligned(env, dst)
    res = []
    for j in range(6):
        sc = []
        for L in lags:
            a=[];b=[]
            for x,y in zip(X,Y):
                if len(x) <= 40: continue
                dx = np.diff(x[:,j]); dy = np.diff(y[:,j])
                a.append(dx[:len(dx)-L][24-L if False else 0:]); b.append(dy[L:])
            a=np.concatenate(a); b=np.concatenate(b)
            g = (a@b)/(a@a); r = 1-np.sum((b-g*a)**2)/np.sum(b**2)
            sc.append((r,g,L))
        best = max(sc)
        res.append(f"{J[j]}: lag {best[2]} steps gain {best[1]:.2f} R2 {best[0]:.2f}")
    return res
for env in ('tr','tg'):
    for src in ('filt','ref'):
        print(env, src,'-> q', lagfit(env,src))
```