HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. Its velocity signals are therefore about 0.7× the training size, the policy reads that as "arriving" and closes the gripper early, and its delayed fast feedback makes the joint and gripper commands oscillate. Together these spoil the approach and grasp.

The loop probe is now validated in both environments with the original policy, using recorded pre-grasp states. In training it gives a minimum finger opening of 72.2 mm (recorded 73.0), a mean of 77.7 (77.6), closing-command fraction 0.085 (0.087) and 5.8 cm of approach progress per 30 steps (6.8). In the target it gives 55.5 (56.6), 69.2 (70.0), 0.258 (0.242) and 5.2 (5.4). Run from training start states, the target plant alone drives the minimum opening down to 59 mm and the closing fraction up to 0.22. So the probe isolates the environment effect, and I can use it to compare edits on the metrics that matter for the topples. I'll record the findings in /work/notes.md. Then I'll evaluate the first two principled candidates in both plants. (A) The input calibration: joint_vel read ×1.4, the sustained-speed ratio, with and without joint_acc ×1.6, the acceleration-response ratio. (B) Output gain compensation for the softer servo: joint action rows ×2 ≈ kp ratio. A good candidate brings the target-plant minimum opening back toward about 72 mm and the closing fraction toward about 0.09, without slowing the approach and without degrading the training-plant numbers.

```python
notes = """# Notes (policy repair, PickPlace milk, target env)
## Findings
- Target success 11/20 vs 18/20 on same seeds; phases delayed 30-50 steps.
- Target env = (1) 2-step action delay on ALL 8 action channels (joints: lag-2 fit R2 0.99 vs lag0 0.80; gripper: finger starts moving at t=2 not t=0),
  (2) arm joint servo about half as stiff: fitted kp ~18-24 (train ~50), critically damped; target/train response per action: vel 0.52, acc 0.6, dq 0.5.
  Observations are NOT delayed (reach flag matches obs at offset 0, 100%).
- Failure mechanism: carton toppled before grasp in 7/20 target eps (7/100 train); fingers partly closed (35-45mm < 5cm carton) while hand still
  misaligned (e.g. ep2 2.8cm y offset, 9cm above centre). Also drops after lift (eps 9, 13).
- Policy uses fast derivative inputs (joint_vel, joint_acc, gripper_qvel) for step-to-step action changes (attribution ~all of 2-step action change);
  joint_vel magnitude acts as 'still travelling -> keep gripper open' cue: scaling vel input x0.5 raises far-approach closing cmds 22%->69%.
  Target |joint_vel| ~0.7x, |acc| ~0.5-0.6x of train at the same distance; far-approach a7>0 0.24-0.43 vs 0.20.
- Loop probe (data-fitted: per-joint linear step maps, gripper sign-integrator + fitted finger model, local kinematic map; 30 steps from pre-grasp states)
  reproduces recorded stats: target min opening 55.5mm (rec 56.6), frac a7>0 0.258 (0.242); train 72.2 (73.0), 0.085 (0.087).
"""
open('/work/notes.md','w').write(notes)
mu = NORM['obs_mean']; sdv = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def make_edit(scale_in=None, scale_out=None, base=None):
    Wd = {k: v.copy() for k, v in (base or W).items()}
    for g, s in (scale_in or {}).items():
        sl = OBS_FIELDS[g]
        # raw rescale o' = s*o  ->  x' = s*x + (s-1)*mu/sd
        Wd['b0'] = Wd['b0'] + Wd['W0'][:, sl] @ ((s-1)*mu[sl]/sdv[sl])
        Wd['W0'][:, sl] = Wd['W0'][:, sl]*s
    for rows, s in (scale_out or {}).items():
        Wd['W2'][rows] = Wd['W2'][rows]*s; Wd['b2'][rows] = Wd['b2'][rows]*s
    return Wd
cands = {
 'orig': W,
 'A: vel x1.4': make_edit({'joint_vel':1.4}),
 'A2: vel x1.4, acc x1.6': make_edit({'joint_vel':1.4, 'joint_acc':1.6}),
 'B: joint out x2': make_edit(None, {slice(0,7): 2.0}),
 'C: A + B': make_edit({'joint_vel':1.4}, {slice(0,7): 2.0}),
}
print('[acf1-6, a7 switch, mean|a|, frac a7>0], min open mm, mean open mm, progress cm')
for nm, Wd in cands.items():
    print(f'{nm:24s} TARGET', run_probe(Wd, TGD, 'tg'))
    print(f'{"":24s} TRAIN ', run_probe(Wd, TRD, 'tr'))
```