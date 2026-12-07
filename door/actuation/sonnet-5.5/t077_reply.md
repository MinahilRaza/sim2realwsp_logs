The other failures are a separate, pre-existing policy mode. In every one of them (target ep 9 and train eps 9, 34, 49, 56, 78) the gripper hovers about 4 cm from the handle with `h2e` ≈ (0.02, −0.025, 0.015), d never goes below 0.03, and the handle drifts slightly negative (−0.1 to −0.47) while j3 sits at +1.6–2.9. Nothing in this pattern points to the changed controller: five of them fail identically in the training environment, and the edit does not touch that mode. I'll leave it alone, since a speculative edit there could hurt the approach that already works.

To justify the chosen gain, I'll tabulate its sensitivity. I'll scale all joints together, keeping the j4 and j6 ratios, and report the predicted critical-frame handle speed, j1 saturation, the response ratio in the turning phase on train frames, the approach-phase action change, and the worst delayed-loop pole for j4 and j6. Then I'll update the notes with the full set of results.

```python
base_ratio = g_vec / 1.75          # keeps j4, j6 proportionally lower
print(' G     crit dh   j1sat  resp(turn) resp(appr) |da|appr  maxpole j4  j6   ')
for G in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5]:
    gv = G*base_ratio
    Wg = {n: load_original(n).copy() for n in NAMES}; Wg['W2'][:7] *= gv[:,None]; Wg['b2'][:7] *= gv
    af = actW(Wg, crit)
    dhc = (af[:,:7]@b_tg[:7]).mean(); sat1 = (af[:,1]>0.999).mean()
    a_g = actW(Wg, O_tr_all)[:,:7]
    m_turn = (rho*a_g*a_o)[ph_tr==2].sum()/(a_o*a_o)[ph_tr==2].sum(); m_app = (rho*a_g*a_o)[ph_tr==0].sum()/(a_o*a_o)[ph_tr==0].sum()
    dapp = np.abs(a_g-a_o)[ph_tr==0].mean()
    poles = []
    for j in (4, 6):
        k1 = c4t[j]*gv[j]*(Kv[j]+Ka[j]/dt_); k0 = -c4t[j]*gv[j]*Ka[j]/dt_
        poles.append(np.abs(np.roots([1,-c3t[j],0,k1,k0])).max())
    print(f'{G:4.2f}   {dhc:.4f}   {sat1:.2f}    {m_turn:.2f}       {m_app:.2f}      {dapp:.3f}     {poles[0]:.3f} {poles[1]:.3f}')

notes_tail = """
## Alternatives compared (offline)
- A gain (SUBMITTED): critical-frame push j0 .70->.99, j1 .77->.95, j5 .59->.85; predicted handle speed +34..+51% in each of 8 failing eps (.0047-.0055 -> .0067-.0075; successes orig .0075); response ratio (target dyn + edit)/(train dyn + orig) 0.68-0.76 in all phases, same for all yaw bins (0.68/0.68/0.69), cos-sim 0.98; mean |da| 0.09-0.14.
- C delay anticipation q+tau*dq: |da| 0.014, critical-frame j1 0.77->0.76 -> negligible, not submitted.
- B handle-angle gate on top-40 phase units (via W0[:,13], b0): restores j1 at stall (-0.22 -> +1.0) and critical frames (1.0) but changes approach actions by 0.28-0.30 (train and target-success eps) because a linear gate in layer 0 is not one-sided -> rejected (also a hack on phase logic).
- handle_qpos scaling: wrong direction (j1 -0.40 -> -0.16 as h 0->1.57), rejected.
- Non-yaw failures (target ep 9; train eps 9,34,49,56,78): gripper hovers ~4 cm from handle, d never <0.03, handle drifts negative; same in train => pre-existing policy mode, untouched.
## Current best: /work/best_1 (W2, b2 rows 0-6 x [1.75,1.75,1.75,1.75,1.4,1.75,1.5]). Expected: low-yaw stalls (8/20 target eps) mostly resolved; high-yaw successes keep succeeding; train-env behaviour over-driven (not required).
"""
open('/work/notes.md','a').write(notes_tail)
print(open('/work/notes.md').read()[-600:])
```