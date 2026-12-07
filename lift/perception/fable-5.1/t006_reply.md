HYPOTHESIS: the target environment corrupts only the cube-position sensor (observed cube_pos / gripper_to_cube_pos = true + 1.0 cm x-bias + 3 mm white noise); the policy therefore grasps off-centre and reacts to the noise with jittery arm/gripper commands, so some lifted cubes slip and fall.

The reward check confirms it: in training the recorded reward is exactly the shaped reward of the observed distance (100% consistent), in the target it is not (15%), and subtracting the 1 cm x-bias from the observation roughly halves the residual mismatch, leaving only the 3 mm noise. So the physics is unchanged and the network simply reads a wrong cube position. Next I need to know how the three lifted-then-dropped target episodes (0, 10, 11) lose the cube: I will plot/print the cube height, the gripper command a[7], the finger opening and the observed gripper-to-cube vector around the drop, and compare the frame-to-frame action jitter (std of Δa) between training and target during the holding phase. If the gripper command dips toward "open" or the arm commands jitter strongly only in the target, the noise is the mechanism; if the cube slides out slowly with a stable gripper command, the off-centre grasp from the bias is the mechanism.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axes = plt.subplots(4, 2, figsize=(14, 12))
for k, e in enumerate([0, 10, 11, 18]):
    ax = axes[k,0]
    ax.plot(obs_tr[e,:,2], label='train cube z'); ax.plot(obs_tg[e,:,2], label='target cube z', alpha=.7)
    ax.plot(obs_tr[e,:,47], '--', label='train eef z'); ax.plot(obs_tg[e,:,47], '--', label='target eef z', alpha=.7)
    ax.set_title(f'ep {e} heights'); ax.legend(fontsize=7)
    ax = axes[k,1]
    ax.plot(act_tr[e,:,7], label='train a7'); ax.plot(act_tg[e,:,7], label='target a7', alpha=.7)
    ax.plot(obs_tr[e,:,56]*20, label='train finger qpos*20'); ax.plot(obs_tg[e,:,56]*20, label='target finger*20', alpha=.7)
    ax.set_title(f'ep {e} gripper'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('/work/fail_eps.png', dpi=80)
# drop times and action jitter
for e in [0,10,11]:
    z = obs_tg[e,:,2]; lifted = z > 0.84
    idx = np.where(lifted)[0]; print('ep', e, 'lifted from', idx[0], 'to', idx[-1], '; a7 min during lift:', act_tg[e, idx[0]:idx[-1], 7].min().round(3), 'finger qpos at drop:', obs_tg[e, idx[-1]-5:idx[-1]+5, 56].round(4))
# jitter of actions during holding phase (steps 150-450) for successful episodes
def jitter(A, eps, lo=150, hi=450):
    d = np.diff(A[eps, lo:hi, :], axis=1); return d.std(axis=(0,1))
good_tg = [e for e in range(20) if tg['success'][e]]
print('train action step-to-step std (hold phase):', jitter(act_tr, list(range(20))))
print('target action step-to-step std (hold phase):', jitter(act_tg, good_tg))
print('train a7 mean hold:', act_tr[:20,150:450,7].mean().round(3), 'target:', act_tg[good_tg,150:450,7].mean().round(3), 'min target a7 in hold:', act_tg[good_tg,150:450,7].min().round(3))
```