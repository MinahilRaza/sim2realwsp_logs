HYPOTHESIS: the edits are validated offline. E2 leaves the approach and descent unchanged (the pre-close action change is entirely E1's 0.008). In the hold it adds the intended +4 mm/step of commanded lift, a predicted equilibrium rise of about 6.5 mm, which restores the training hold height. The ungated bias is similar in the hold but touches the approach, and a global arm-gain increase is both far less effective (+1.4 mm) and far more disruptive (0.037-0.040 action change before closing).

E1 changes pre-close actions by only 0.008 on average and flips 0.5% of the gripper signs. E2's gate is effectively off before the closing (the extra arm action change is 0.0000) and fully on in the lift and hold (+3.7 to +4.7 mm/step). I'll save E1+E2 now (b0, W2, b2), keep a copy as best_1, and write the notes file. After that I'll use the remaining runs to look for a cleaner way to reduce the fingertip-on-cube stalls.

```python
import numpy as np, os, shutil
save_edit('b0', W_new['b0']); save_edit('W2', W_new['W2']); save_edit('b2', W_new['b2'])
print('edited tensors:', edited())
# sanity: only b0, W2, b2 differ from original; shapes unchanged
for k in NAMES:
    cur=load(k); org=load_original(k)
    print(k, cur.shape, 'max|diff|=%.4g'%np.abs(cur-org).max(), ' changed entries:', int((np.abs(cur-org)>0).sum()))
# W2 changes only in column 125
dW2 = load('W2')-load_original('W2'); print('W2 changed columns:', np.where(np.abs(dW2).sum(0)>0)[0])
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/'+f)
notes = """# NOTES (policy repair, Lift, target env)
## Findings
- Target vs matched train: success 17/20 vs 19/20, returns 366 vs 402. Reach/approach dynamics identical (free-motion commanded vs actual displacement same).
- Target cube is physically LARGER: resting z 0.8243 vs 0.8207 (+3.5 mm), half-size 0.0238-0.0248 vs 0.0198-0.0217, held finger width 0.0505 vs 0.042. Reward/success flags consistent with obs (not sensor offset). Same density => ~0.041 kg heavier (LS from joint-action vs J_z: 0.041 kg, corr 0.97).
- Failure mode A (geometric): less lateral clearance for open fingers (0.04 - half_extent - |g2c y|). 4/20 target episodes (2,6,16,18) have fingertips land on cube top (hand stalls 7.7 mm above top, margin -0.005..-0.009 m); train 3/100. Policy then reads 'stopped' via joint_vel (dA_grip -0.47 when replaced) and closes gripper too early. No clean weight fix found: scaling g2c y reading by m raises a_grip too (+0.14 m=2), single-unit selection cannot separate; g2c z scaling does not affect stall closing.
- Failure mode B (hold sag): policy has no integral action; position-feedback gain -0.62 mm/step per mm; extra weight acts like -3.3..-3.5 mm/step bias => ~6 mm lower hold (eef 0.858 vs 0.865), plus cube slips 7 mm in grasp -> cube z ~0.850, near 0.84. Hold collapse (>10% steps below thr) 27% of lifted target eps vs 10% train.
- Gripper command not the issue (sign-integrator c=1 in 95% steps both envs).
## Edits (saved; copy in /work/best_1)
- E1 (input calibration): b0 -= W0[:,j]*0.0035/sd_j for j in (cube_pos z=2, g2c z=9): reading of cube height shifted -3.5 mm (cube size diff). Exact input shift.
- E2 (payload feed-forward, gated by native hold-detector layer-1 unit 125 (+1 hold,-1 approach)): W2[:,125]+=d/2, b2+=d/2, d = 1.5*0.041*9.81/2.5*J_z(q_hold) (joints 1,3,5: -0.136,+0.067,+0.029). Offline: pre-close actions unchanged (E2 adds 0), hold commanded z +4.05 mm/step -> predicted eq rise 6.5 mm.
## Alternatives compared (offline): ungated bias (changes approach), arm gain x1.3 (eq rise only 1.4 mm, 5x larger approach disturbance), width remap about open k=1.2 (y command +4.6 mm/step in hold, no demonstrated benefit -> not used).
"""
open('/work/notes.md','w').write(notes)
print('saved notes')
```