HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The policy aims its grasp 2.1 cm off the real carton. Removing the bias at the first layer, with orientation-aware compensation, should restore training-like behaviour.

The orientation-aware edit B restores the original actions to the noise floor in every phase:

| Phase | B (bias+noise) | Noise only, original | Edit A | Unedited |
|---|---|---|---|---|
| Pre-grasp | 0.0171 | 0.0164 | 0.029 | 0.096 |
| Near grasp | 0.0266 | 0.0263 | 0.039 | 0.131 |
| After grasp | 0.0127 | 0.0116 | 0.038 | 0.064 |

So B removes essentially all of the bias effect, while the constant edit A leaves about a third of it, largest near grasp, where precision matters most. On clean training observations both edits shift the actions by about as much as the bias did (B: 0.095 pre-grasp). That is expected: the training environment would now present a phantom carton at true − b, so the reported training score will probably drop. Next I'll check B on states actually visited in the target, including off-nominal orientations after the carton was knocked:
- compare edited actions on the recorded target observations with original actions on the same observations after removing the bias exactly (noise left in);
- report the linearization error of R(q)^T b on target states.

Agreement there (|Δa| ≪ 0.02) would show the correction holds across the target's state distribution, not just training states.

```python
Otg = o_tg
def debias_exact(O, b):
    O2 = O.copy(); O2[...,7:10] -= b
    R = Rot.from_quat(O[...,s_q].reshape(-1,4))
    O2[...,0:3] -= R.inv().apply(np.broadcast_to(b,(R.__len__(),3))).reshape(O.shape[:-1]+(3,))
    return O2
Otg_db = debias_exact(Otg, bvec)
A_ref = act(W_orig, Otg_db)
fg_tg = tg['phase_first_step'][:,1]
pre_tg = t_idx < np.where(fg_tg>0, fg_tg, 500)[:,None]
for nm, Wd in [('orig',W_orig),('A const',WA),('B linear',WB)]:
    d = np.abs(act(Wd, Otg)-A_ref)
    print(nm, 'target states: |da| vs exact-debiased ref: pre', d[pre_tg][:,:7].mean().round(4), 'post', d[~pre_tg][:,:7].mean().round(4), 'max joint', d[...,:7].max().round(3), 'grip', d[...,7].mean().round(4))
Qt = Otg[...,s_q].reshape(-1,4)
err_t = np.linalg.norm(lin(Qt)-Rtb(Qt,bvec),axis=1)
print('linearization error on target states median/90/99/max (m)', np.percentile(err_t,[50,90,99,100]).round(4))
err_all_tr = np.linalg.norm(lin(Q)-true_f,axis=1)
print('train all states 99%/max', np.percentile(err_all_tr,[99,100]).round(4))
```