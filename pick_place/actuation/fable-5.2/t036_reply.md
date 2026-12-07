HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The self-consistency check supports the edit: in the finger states where a cycle needs a close command to keep going, the edited network issues one in 1% (open and still) and 4-5% (re-opening fast) of recorded target approach states, against 15% and 44-51% for the original and 6% for training in the open-and-still state; by step window the share in open or re-opening states drops to 1-2% from step 12 onward. So the recorded oscillation is not self-sustaining under the edit. The last robustness item is to see in which phases of the task the edit changes the actions, on all recorded situations in both environments: I will tabulate the mean change of the clipped arm and gripper commands and the gripper sign-change rate by phase (approach, closing, holding before the compartment, over the compartment, after release) for all 20 target and all 100 training rollouts. I expect the changes to concentrate in the approach and closing in the target, small changes while holding, and moderate changes on training states, since there the edited network over-reads the speed.

```python
def phase_masks(d):
    E_, T_ = d['phases'].shape[:2]
    ph = d['phases']; pfs = d['phase_first_step']
    t = np.arange(T_)[None, :].repeat(E_, 0)
    g1 = np.where(pfs[:, 1] >= 0, pfs[:, 1], 10**6)[:, None]
    last_g = np.array([np.max(np.nonzero(ph[e, :, 1])[0]) if ph[e, :, 1].any() else -1 for e in range(E_)])[:, None]
    over = ph[:, :, 3] | ph[:, :, 4]
    masks = {
        'approach (to 10 before 1st grasp)': (t >= 3) & (t < g1 - 10) & (t < 250),
        'closing (10 steps before 1st grasp)': (t >= g1 - 10) & (t < g1),
        'holding, not over compartment': ph[:, :, 1] & ~ph[:, :, 3],
        'holding, over compartment': ph[:, :, 1] & ph[:, :, 3],
        'after last contact (to end)': (t > last_g) & (last_g >= 0) & ph[:, :, 4],
        'never grasped episodes (t>=3)': (t >= 3) & (pfs[:, 1] < 0)[:, None],
    }
    return masks
def phase_table(d, obs, name):
    o0 = outs_of(W_orig, obs); o1 = outs_of(Wc, obs)
    c0 = np.clip(o0, -1, 1); c1 = np.clip(o1, -1, 1)
    print(f'{name}: phase | n steps | mean |change| arm cmd | gripper cmd | gripper sign changed | arm sign changed | gripper close share orig -> edited')
    for k, m in phase_masks(d).items():
        if m.sum() == 0: continue
        print(f'  {k:36s} {m.sum():6d} | {np.abs(c1 - c0)[m][:, :7].mean():.3f} | {np.abs(c1 - c0)[m][:, 7].mean():.3f} | {(np.sign(o1[m][:, 7]) != np.sign(o0[m][:, 7])).mean():.3f} | {(np.sign(o1[m][:, :7]) != np.sign(o0[m][:, :7])).mean():.3f} | {(o0[m][:, 7] > 0).mean():.2f} -> {(o1[m][:, 7] > 0).mean():.2f}')
phase_table(tg, obs_tg, 'TARGET (20 rollouts)')
phase_table(tr, obs_tr, 'TRAINING (100 rollouts)')
# per target episode: gripper close share in approach, original vs edited
m = phase_masks(tg)['approach (to 10 before 1st grasp)']
print('\nper target episode, approach close share original -> edited:')
print('  ' + '  '.join(f'{e}:{(base_out[e][m[e]][:, 7] > 0).mean():.2f}->{(oX_tg[e][m[e]][:, 7] > 0).mean():.2f}' for e in range(20)))
```