HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop/wall earlier and further inboard than in training, and there the arm sticks (friction/geometric block) instead of sliding outward and down onto the bar as it does in training.

This is a key result: the same contact event — hand stationary 2 cm above the handle, 1–9 cm inboard — happens in training too (41 arm-episodes, mostly arm0), but there it lasts 1–10 steps and the hand then moves ~2–6 cm toward the bar while descending 1.5–2 cm to grasp (no rise at all). In the target the failures stay in that state for the whole episode, while the target successes recover the same way as training after 5–24 steps. So the float (a small lift to relieve friction) is a plausible unblock, but I should understand what differs: the stall position (target 3.8–9 cm inboard vs training 1–6 cm), the fingertip placement relative to the wall/posts, and the policy's intended out/down command ratio there. I will compare fingertip positions in the handle frame, gripper opening, and intended handle-frame motion at stall onset for training recoveries, target recoveries and target failures. If target failures are distinguished by a fingertip beyond the wall (geometric block) rather than by a lower out/down intent, the float would only help if it lifts the fingertip over the obstacle — which affects the required lift amount.

```python
print(inspect.getsource(handle_frame)[:900])
def stall_detail(O, A, e, r, t0):
    o = O[e,t0]; a = A[e,t0]
    Hf = handle_frame(o, r); hp = o[F[f'handle{r}_xpos']]
    pc = Hf@(o[0:3]-hp)                      # pot centre in handle frame
    f1,f2,yh,xh,zh = finger_positions(o,r)
    f1h = Hf@(f1-hp); f2h = Hf@(f2-hp)
    im = intended_motion(o,a,r)*1000           # mm/step in handle frame
    gq = o[F[f'robot{r}_gripper_qpos']]
    return np.r_[pc[0]*1000, f1h*1000, f2h*1000, im, gq*1000]
A_tr_ = tr['actions']; A_tg_ = tg['actions']
cols = ['pc_out','f1o','f1s','f1u','f2o','f2s','f2u','im_out','im_side','im_up','gq0','gq1']
dtg = recovery_table(O_tg, PH_tg, g0_tg, g1_tg, tg['seed'], succ_tg_)
rows=[]
for df_,O,A,lab in ((dtg,O_tg,A_tg_,'tg'),(dtr,O_tr,A_tr_,'tr')):
    for _,rw in df_.iterrows():
        e = int(np.where((tg if lab=='tg' else tr)['seed']==rw.seed)[0][0])
        rec = 'fail' if rw.grasp_t<0 else ('late' if rw.n_pre>50 else 'recov')
        rows.append([lab, rw.seed, rw.arm, rw.t0, rw.burst, rec, *np.round(stall_detail(O,A,e,int(rw.arm),int(rw.t0)),1)])
dsd = pd.DataFrame(rows, columns=['env','seed','arm','t0','burst','kind']+cols)
print(dsd.to_string())
print(dsd.groupby(['env','kind'])[['pc_out','f1o','f2o','f1u','f2u','im_out','im_side','im_up']].median().round(1))
```