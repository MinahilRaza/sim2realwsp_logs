HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while its arm schedule keeps its training timing; robot0 therefore starts moving while its fingers are still closing, and the grasp slips or loads off-centre.

The gripper-only semi-closed loop in run 43 is not informative as a timing check. The model tracks free closing (mean error 0.007 m), but it ignores contact. In the recorded data the fingers often stop on the handle above 0.035 m, so "gap < 0.035" mostly measures free-air closing time, which is why recorded and simulated times differ by 100+ steps in some episodes. The relative-to-lift numbers are also confounded: the recorded target lift onsets of the failing episodes are delayed or absent. So I cannot judge the needed lead from this.

I will look directly at matched train/target timelines for two env-caused failures, seed 73 (off-centre grasp) and seed 65 (grip site leaves the handle). For each I print the gap, finger velocity, d0, grasp flags, the grip-site z and the pot height around the grasp. The question is how many steps the target's fingers lag at the moment the arm starts moving. If the lag is about 5-7 steps and d0 is still small at the earlier time, a 5-6 step lead from F1 should restore the training contact timing. If instead the grip site drifts away before even a fast close could finish, the arm schedule itself has to change (F2-like).

```python
pot_bottom = lambda o: o[...,2]-0.07-0.80
def timeline(seed, t0, t1, step=2):
    et=int(np.where(seeds_tg==seed)[0][0]); er=seed
    print(f'--- seed {seed}: train success {tr["success"][er]} lift {tr["phase_first_step"][er]} | target success {tg["success"][et]} lift {tg["phase_first_step"][et]}')
    print(' t | TRAIN gap  v    d0   g0 g1  ez    pot  a7 | TARGET gap  v    d0   g0 g1  ez    pot  a7')
    for t in range(t0,t1,step):
        ro,go=obs_tr[er,t],obs_tg[et,t]
        f=lambda o,ph,a: f'{o[65]-o[66]:.3f} {o[67]-o[68]:+.3f} {np.linalg.norm(o[13:16]):.3f} {int(ph[2])}  {int(ph[3])} {o[56]:.3f} {pot_bottom(o):+.3f} {a[7]:+.2f}'
        print(f'{t:3d}| {f(ro,ph_tr[er,t],act_tr[er,t])} | {f(go,ph_tg[et,t],act_tg[et,t])}')
timeline(73, 24, 80)
timeline(65, 24, 90, 3)
```