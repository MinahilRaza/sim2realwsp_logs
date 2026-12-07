HYPOTHESIS: The target corrupts only the carton-position observation: milk_pos_obs = true + b + n_t and milk_to_eef_pos_obs = clean + R_t^T (b + n_t), with b ≈ (+1.49, +1.50, 0) cm constant and n_t ≈ 3 mm white noise. The policy positions the gripper relative to a phantom carton 2.1 cm away, so the fingers close off-target and grasps miss or are weak.

The place-flag test was uninformative: the carton never sits near a compartment boundary, so raw and de-biased positions agree equally well (2 disagreements each). b being identical across all 20 episodes (0.5 mm spread, as expected from averaging the noise) remains the strongest evidence that it is a fixed sensor bias. Now I want to see the mechanism of failure directly. At the first gripper-close command, I'll measure where the gripper really is relative to the real carton (whose position before contact is known from the matched training episode), in target versus training. If the target offset is shifted by about b, rotated into the gripper frame, compared with training, the bias is causing the misplaced grasp. I'll also count gripper close/open cycles and grasp onsets to see whether failed episodes keep retrying.

```python
def first_close(A, thr=0.0):
    c = A[:,7]>thr
    return int(np.argmax(c)) if c.any() else -1
rows=[]
for e in range(20):
    for name,O,A in [('tr',o_tr[e],a_tr[e]),('tg',o_tg[e],a_tg[e])]:
        t = first_close(A)
        true = o_tr[e,30,F['milk_pos']]  # resting true pos (before any contact in both)
        R = Rot.from_quat(O[t,F['eef_quat']])
        rel_true = R.inv().apply(true - O[t,F['eef_pos']])
        rel_world = true - O[t,F['eef_pos']]
        rows.append((tg['seed'][e], name, t, *rel_world.round(3), np.linalg.norm(rel_world[:2]).round(3)))
df = pd.DataFrame(rows, columns=['seed','env','t_close','dx','dy','dz','dxy'])
piv = df.pivot(index='seed', columns='env')
print(piv[['t_close','dx','dy','dz']])
d = piv['dx']['tg']-piv['dx']['tr'], piv['dy']['tg']-piv['dy']['tr']
print('mean shift of true carton-minus-eef (tg - tr) at first close:', np.mean(d[0]).round(4), np.mean(d[1]).round(4))
# grasp onsets count and close cycles
def onsets(x): return int(((x[1:]>0)&(x[:-1]==0)).sum() + (x[0]>0))
print('grasp onsets tg', [onsets(tg['phases'][e,:,1].astype(int)) for e in range(20)])
print('grasp onsets tr', [onsets(tr['phases'][idx[e],:,1].astype(int)) for e in range(20)])
print('success tg', tg['success'].astype(int))
```