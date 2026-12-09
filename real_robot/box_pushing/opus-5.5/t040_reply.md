HYPOTHESIS: The main cause of target failure is the target controller's ±0.15 per-component base velocity cap, half the trained ±0.3. It distorts the policy's walking direction (mean 10.6°, p90 17.7°) and orbit curvature (52% of orbiting steps off by >10%), and halves the speed. The real Spot's slower lateral response (0.5 s vs 0.14 s) adds overshoot.

The mapping comparison clearly favours exact half-scaling. Fix A has zero direction and curvature distortion and gives up only 11% of mean speed relative to the original under the cap (speed ratio 0.500 vs 0.561). The intermediate scalings (s = 0.6, 0.75) gain just 3-7% speed but keep 3-6° mean direction error. The per-axis alternative Z keeps the full orbit-radius distortion. I will now record the diagnosis, the candidate comparison and the current best edit (Fix A, saved in /work/best_1) in /work/notes.md. Then I will check the input-side complement, Fix B (×2 on the base velocity inputs vx, vy and yaw rate), by task phase. B should only make small changes, mainly where the policy reads base motion, and none of them should be concentrated in one phase or episode. If B's changes are small and spread evenly, it is a safe consistency addition to A.

```python
notes_add = """
## More findings
- Base response model fit (cmd->measured, dead time d + 1st-order tau): TARGET vx d=7,tau=.148 | vy d=19,tau=.124 | wz d=8,tau=.027 ; TRAIN vx d=3,tau=.057 | vy d=1,tau=.119 | wz d=0,tau=.105.
  Effective lag target vx .29s vy .50s wz .19s vs train .12/.14/.11. Arm-control stage velocity gain ~0.97 in both.
- Under half-speed time-scaling (Fix A) lag in training-equivalent time: vx .145 (train .12), vy .25 (.14), wz .095 (.105) -> only vy stays longer.
- Body pitch command dropped on robot (pose_target=0) -> level body; arm-control net gives sh1 ref 0.28 vs ~0.40 in train for same clamped cmd (0.45). Policy insensitive to sh1 reading (|da|<=0.011 for 0.12 rad). el0 clamped ~1.15 abs in both.
- ee_to_box z insensitive (|da|<=0.004). Box mocap tilt ~5deg (box-fixed, varies 1-7 deg, correlates with box z -> partly physical); tilt-free box_rot changes actions mean<=0.024 -> left alone.
- Box rotates more per m in target (median 138 vs 103 deg/m).
- Box moved 0.14-0.38 m before first forearm 'near' in targets 0,4,5,11,15 (push with arm end during approach).
- Ceiling under perfect 2x time-scaling: train success within 30 s = 49% (all100), 38% (matched16). Target now 19% (3/16).

## Edits
- Fix A (SAVED, /work/best_1): W3[0:3]*=0.5, b3[0:3]*=0.5, W0[:,34:37]*=2. Exact: arm outputs identical, vel outputs exactly halved given compensated last_action feedback; executed cmd = 0.15*clip(a) = 0.5*training cmd.
  Direction error 0.0 deg (orig under cap: 10.6 mean / 17.7 p90 on target outputs); speed ratio 0.50 vs 0.56 orig.
- Compared mappings: s=0.6 (dir err 2.95, speed .515), s=0.75 (6.4, .534), Z vx-only (6.5, .533) -> A dominates.
- Fix B candidate: W0[:,[0,1,5]]*=2 (time-scaled velocity perception). Target noise x2 (.042,.035,.106) ~ train noise (.029,.033,.106). Effect on actions small (mean |da|<=0.02).
"""
open('/work/notes.md','a').write(notes_add)
# Phase-wise effect of B on top of A, on target obs (edited feedback)
def phase_masks(D,E):
    ph=np.concatenate([D['phases'][k,:int(D['length'][k])] for k in range(E)])
    return {'far(not near, not moving)':(~ph[:,0])&(~ph[:,1]), 'near':ph[:,0], 'moving & not near':ph[:,1]&~ph[:,0], 'at_goal':ph[:,2]}
for lab,D,E,X in [('target',tg,16,Otg),('train',tr,100,Otr)]:
    Xe=X.copy(); Xe[:,34:37]*=0.5
    if lab=='train': Xe[:,[0,1,5]]*=0.5
    aA=np.clip(fwd(WA,Xe),-1,1); aAB=np.clip(fwd(WAB,Xe),-1,1); d=np.abs(aAB-aA)
    for nm,m in phase_masks(D,E).items():
        print(lab, '%-26s n=%6d mean|dA->AB| %s  max %s'%(nm, m.sum(), d[m].mean(0).round(3), d[m].max(0).round(2)))
```