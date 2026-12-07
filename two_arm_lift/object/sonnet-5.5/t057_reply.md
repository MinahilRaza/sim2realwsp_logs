HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's descent profile, learned for a fixed handle height, brings the fingers to the higher bar or rim while the gripper is still 4-5 cm inward, so it lands on top instead of straddling the bar.

Run 56 showed that an upward command added along each arm's pure-raise joint direction does not make the arm climb indefinitely. It delays the descent: at amplitude 0.2, robot0 is 1.6 cm higher at step 40 but reaches a similar depth later. The policy keeps its horizontal feedback, so the gripper gets over the bar while still high. That is the behaviour the target needs.

Next I'll define a model-based landing metric: an arm is "clean" if, when it first comes within 2 cm radially of the bar (radial offset > -0.02), its height above the bar centre is still above 2.2 cm. Before trusting it, I'll check that it separates the original policy in the two environments (training mostly clean, target mostly landing). Then I'll score the constant upward-bias candidate at several strengths on all 20 target and 30 training seeds.

```python
def land_metric(paths, ztop=0.022, yover=-0.02):
    out=[]
    for p in paths:
        over = np.where(p[:,1] > yover)[0]
        below = np.where(p[:,2] < ztop)[0]
        t_over = over[0] if len(over) else 10**6; t_below = below[0] if len(below) else 10**6
        if t_over==10**6 and t_below==10**6: out.append('hover')
        elif t_over <= t_below: out.append('clean')
        else: out.append('land')
    return np.array(out)
def eval_model(W, D, eps, T=60, tf=None, amp=0.0):
    P = {0:[],1:[]}
    for ep in eps:
        if amp: trj,_ = model_rollout_bias(W,D,ep,T,amp)
        elif tf is not None: trj,_ = model_rollout_T(W,D,ep,T,tf)
        else: trj,_ = model_rollout(W,D,ep,T=T)
        d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    L = {r: land_metric(P[r]) for r in (0,1)}
    return L, P
def fmt(L):
    return ' '.join(f"r{r}: clean {np.mean(L[r]=='clean'):.2f} land {np.mean(L[r]=='land'):.2f} hover {np.mean(L[r]=='hover'):.2f}" for r in (0,1)) + f" | both clean {np.mean((L[0]=='clean')&(L[1]=='clean')):.2f}"
tr_eps = range(30); tg_eps = range(20)
RES = {}
for amp in [0.0, 0.15, 0.3, 0.45]:
    Ltr,_ = eval_model(W, tr, tr_eps, amp=amp); Ltg,_ = eval_model(W, tg, tg_eps, amp=amp)
    RES[amp]=(Ltr,Ltg)
    print(f'bias {amp}: TRAIN', fmt(Ltr)); print(f'bias {amp}: TARGET', fmt(Ltg))
# consistency of metric with recorded stuck labels (target, original): model 'land' vs recorded stuck
Lt0 = RES[0.0][1]
for r in (0,1):
    st = A_tg[A_tg.r==r].stuck.values
    print('robot',r,'recorded stuck vs model land: agree', np.mean((Lt0[r]=='land')==st).round(2), '| model land among stuck', np.mean(Lt0[r][st]=='land').round(2), 'among not stuck', np.mean(Lt0[r][~st]=='land').round(2))
```