HYPOTHESIS: Carton-position sensor corruption, as established. milk_pos = true + (≈0.015, ≈0.015, 0) m + 3 mm noise. milk_to_eef_pos carries the same per-step error as the current step's milk_pos, rotated into the gripper frame, so the policy's estimate of where the carton sits relative to the hand is biased by about 2 cm.

The world-frame residual of the target milk_to_eef_pos correlates at 0.97 (x, z) and 0.6 (y) with the current step's milk_pos error, not the previous step's. Its mean is about (0.012, 0.019, 0), close to but not exactly the milk_pos bias. The imperfect y match and the mean mismatch suggest my frame conversion is slightly off. Candidates are a lagged rotation, an error added in the gripper frame, or the true relative position computed from the settled carton. Next I will express the m2e error in the gripper frame and compare it with R(q_t)^T·err_t and R(q_{t−1})^T·err_t. I will also fit a 3×3 linear map from err_t to the gripper-frame m2e error, purely as a data model. If that map equals R^T, the target simply computes both fields from a corrupted carton position. Knowing this decides whether a constant first-layer bias correction can be exact.

```python
rows_err=[]; rows_m=[]; rows_pred_t=[]; rows_pred_tm1=[]
for e in range(20):
    o = tgo[e]; p = true_pos[e]
    gfirst = np.where(tg['phases'][e][:,1])[0]; g0 = gfirst[0] if len(gfirst) else 499
    T = min(g0, 60)
    t = np.arange(1, T)
    Rm1 = Rot.from_quat(o[t-1,52:56]); Rt = Rot.from_quat(o[t,52:56])
    m2e_true = Rm1.inv().apply(p - o[t-1,49:52])
    m_err = o[t,0:3] - m2e_true
    err_t = o[t,7:10]-p
    rows_err.append(err_t); rows_m.append(m_err)
    rows_pred_t.append(Rt.inv().apply(err_t)); rows_pred_tm1.append(Rm1.inv().apply(o[t-1,7:10]-p))
E = np.concatenate(rows_err); M = np.concatenate(rows_m); P1=np.concatenate(rows_pred_t); P0=np.concatenate(rows_pred_tm1)
print('n', len(E))
print('m2e err (gripper frame) mean', M.mean(0), 'std', M.std(0))
print('resid vs R_t^T err_t: mean abs', np.abs(M-P1).mean(0), ' vs R_{t-1}^T err_{t-1}', np.abs(M-P0).mean(0))
A,_,_,_ = np.linalg.lstsq(np.c_[E, np.ones(len(E))], M, rcond=None)
print('linear map err_t -> m2e err:\n', A.T)
print('typical R^T at these steps (first ep, step 1):\n', Rot.from_quat(tgo[0,1,52:56]).inv().as_matrix())
print('residual std after linear map', (M - np.c_[E,np.ones(len(E))]@A).std(0))
```