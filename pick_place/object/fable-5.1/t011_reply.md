HYPOTHESIS: The target carton is ~3.7 cm shorter (centre z 0.862 vs 0.881); the policy's descent/closing sequence is keyed to the absolute arm configuration (hand ~0.92 m) and barely to the carton-height cues, so it closes with the grip site only ~1-1.5 cm below the shorter carton's top edge and the carton slips out or gets knocked over.

The fine series confirms it: in both environments the hand plunges at the same steps (91-103), the fingers start closing at step 95-97, and lift starts at 105; the target hand bottoms out only 9 mm lower (0.915 vs 0.924) while the carton top is 18.5 mm lower, so the fingers end up on the top edge (finger qpos → 0.005: slipped off). Next I test the candidate mechanism for a fix: if the network's descent endpoint is a function of the perceived joint configuration, then feeding it joint angles that correspond to a hand 2 cm higher (δq from the FK Jacobian pseudo-inverse) should produce a more negative commanded dz and a delayed close command on final-descent observations; I check this on recorded final-descent samples from both environments and at several strengths (1, 2, 3 cm).

```python
def q_shift_for_dz(q, dz):
    J = jac(q)
    return np.linalg.pinv(J) @ np.array([0,0,dz])
def perceive_higher(Oin, dz, shift_eef=True):
    Op = Oin.copy()
    for k in range(len(Oin)):
        q = Oin[k,14:21]; dq = q_shift_for_dz(q, dz)
        Op[k,14:21] = q + dq; Op[k,21:28] = np.cos(q+dq); Op[k,28:35] = np.sin(q+dq)
        if shift_eef: Op[k,51] += dz
    return Op
# target final-descent samples: steps 60..grasp(or 150) with xy dist<0.03 and finger open
rows_t = []
for e in range(20):
    o = TG['obs'][e]; g = TG['phase_first_step'][e][1]; tend = g if g>0 else 150
    for t in range(30, min(tend,150)):
        if np.linalg.norm(o[t,49:51]-o[t,7:9]) < 0.03 and o[t,60] > 0.035: rows_t.append((e,t))
rows_t = np.array(rows_t); Ot = np.stack([TG['obs'][e,t] for e,t in rows_t]); print('target final-descent samples', len(Ot))
d0t, a0t = disp_for(Ot)
print('TRAIN final-descent samples:')
for dz in [0.01, 0.02, 0.03]:
    d, a = disp_for(perceive_higher(Of, dz)); dd = 1000*(d[:,2]-d0f[:,2])
    print(f'  perceive hand +{dz*100:.0f}cm: delta cmd dz pct 10/50/90 = {np.percentile(dd,[10,50,90])} mm/step, delta a7 pct = {np.percentile(a[:,7]-a0f[:,7],[10,50,90])}')
print('TARGET final-descent samples:')
for dz in [0.01, 0.02, 0.03]:
    d, a = disp_for(perceive_higher(Ot, dz)); dd = 1000*(d[:,2]-d0t[:,2])
    print(f'  perceive hand +{dz*100:.0f}cm: delta cmd dz pct 10/50/90 = {np.percentile(dd,[10,50,90])} mm/step, delta a7 pct = {np.percentile(a[:,7]-a0t[:,7],[10,50,90])}')
# also check the actual difference: how do train vs target commanded dz compare at the same steps for seed 1 (already seen). 
# and the sensitivity to perceiving hand LOWER
d, a = disp_for(perceive_higher(Of, -0.02)); print('train perceive -2cm: delta dz pct', np.percentile(1000*(d[:,2]-d0f[:,2]),[10,50,90]), 'a7', np.percentile(a[:,7]-a0f[:,7],[10,50,90]))
```