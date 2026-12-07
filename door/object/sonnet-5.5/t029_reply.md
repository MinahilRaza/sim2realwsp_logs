Uniform arm gain does raise the target turn and pull actions toward training levels (turn 0.40→0.63 at g=2), but it also changes the training reach-phase actions (mean |Δa| 0.18). It recovers only part of the elbow push (joint 3: 0.31→0.50 against 0.8-0.94 in training). So I want to compare a fundamentally different candidate: edit what the policy reads. Scaling the `handle_to_eef` input columns of W0 makes a given eef-handle offset look larger, which acts like a stiffer position-error response. That is a way for the policy to account for an arm that is deflected by a more resistant handle. First I'll record notes. Then I'll compare, on the same offline metrics, scaling h2e (and h2e combined with the gripper reading) against the gain edit, with side effects measured on the training reach phase.

```python
notes = """# Notes (door policy repair)
## Findings
- Target success 2/20 (10%), return 126; train 94/100, return 347.
- Matched episodes identical until a contact step (t0=17..61); free-space dynamics/obs identical -> change is contact/door-handle physics, not robot/obs.
- Target handle turns to ~0.5 at same time (t~90) but then stalls at 0.75-1.07 rad (train reaches 1.4-1.57), snaps back when released (~0.01 rad/step, then fast <0.5). hinge never opens (<0.06) in 18/20.
- In h=0.5-1.0 window: target handle rate 0.0005 vs 0.013/step; arm tracks its commands (v per unit a similar) but policy actions 3x weaker (a1 0.32 vs 0.99). Handle moves ~10x less per unit arm motion.
- Success in target correlates with eef staying close to handle (dist corr -0.80 with hinge max; h2e_y +0.85). Failures sit ~1-1.5cm farther (h2e_y -0.03 vs -0.014) and policy pushes weakly there. Train failure ep11 shows same state sensitivity (d~0.04 -> stall at 0.78).
- Policy outputs in reach identical TG vs TR (|a| 0.67/0.70); turn pre-clip 0.41 vs 0.59, pull 0.34 vs 0.48. Distributed over many units (top12 = 18%).
- Replacing gripper obs by train mean restores joint 3/5 push; h2e restores joints 0/1.
## Candidate A: arm output gain rows0-6 of W2,b2: g=2 -> TG turn |a| 0.40->0.63, but dTR reach 0.18.
"""
open('/work/notes.md','w').write(notes)

def make_h2e_scale(c, cols=(10,11,12)):
    Wc = {n: Worig[n].copy() for n in NAMES}
    for j in cols: Wc['W0'][:, j] *= c
    return Wc
def make_combo(c, g):
    Wc = make_h2e_scale(c)
    for r in range(7): Wc['W2'][r]*=g; Wc['b2'][r]*=g
    return Wc
for c in [1.25,1.5,2.0,3.0]:
    report(make_h2e_scale(c), f'h2e x{c}')
for c,g in [(1.5,1.25),(2.0,1.25),(1.5,1.5)]:
    report(make_combo(c,g), f'h2e x{c} + g{g}')
Wc = make_h2e_scale(2.0)
print('h2e x2 TG turn mean', clipped(Wc,O_tg)[:,100:160,:7].mean((0,1)).round(2), ' TR turn', clipped(Wc,Otr_s)[:,100:160,:7].mean((0,1)).round(2))
print('NORM std for h2e inputs', np.sqrt(NORM['obs_var'][10:13]+NORM['epsilon']))
```