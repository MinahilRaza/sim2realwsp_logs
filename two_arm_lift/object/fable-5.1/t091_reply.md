HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop/wall earlier and further inboard than in training, and there the arm sticks instead of sliding outward and down onto the bar as it does in training.

`intended_batch` (world-frame intended eef motion from the commanded joint deltas via my FK Jacobian) is the working helper; I will project it into the handle frame and rerun the stall-onset comparison: fingertip positions relative to the handle, pot-centre distance (wall location), gripper opening, and intended (inward, along, up) motion for training recoveries, target recoveries and target failures.

```python
def stall_detail(O, A, e, r, t0):
    o = O[e,t0]; a = A[e,t0]
    Hf = handle_frame(o, r); hp = o[F[f'handle{r}_xpos']]
    pc = Hf@(o[0:3]-hp)
    f1,f2,yh,xh,zh = finger_positions(o,r)
    f1h = Hf@(f1-hp); f2h = Hf@(f2-hp)
    im = Hf@intended_batch(o[None],a[None],r)[0]*1000
    gq = o[F[f'robot{r}_gripper_qpos']]
    return np.r_[pc[0]*1000, f1h*1000, f2h*1000, im, gq*1000]
rows=[]
for df_,O,A,lab in ((dtg,O_tg,A_tg_,'tg'),(dtr,O_tr,A_tr_,'tr')):
    seeds_arr = (tg if lab=='tg' else tr)['seed']
    for _,rw in df_.iterrows():
        e = int(np.where(seeds_arr==rw.seed)[0][0])
        rec = 'fail' if rw.grasp_t<0 else ('late' if rw.n_pre>50 else 'recov')
        rows.append([lab, rw.seed, rw.arm, rw.t0, rw.burst, rec, *np.round(stall_detail(O,A,e,int(rw.arm),int(rw.t0)),1)])
dsd = pd.DataFrame(rows, columns=['env','seed','arm','t0','burst','kind']+cols)
print(dsd.to_string())
print(dsd.groupby(['env','kind'])[['pc_out','f1o','f2o','f1u','f2u','im_out','im_side','im_up','gq0']].median().round(1))
```