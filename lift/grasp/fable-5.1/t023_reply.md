HYPOTHESIS: cube loss and tumbling are much more frequent in the target because the stiff (non-impaling) contact makes grasps slip, and once the cube lies on a side face its quaternion x/y components (≈±0.7, i.e. 7–8 training standard deviations) drive the policy into a frozen state (arm action ≈ 0, gripper stuck), which is the deadlock behind both the training and the target failures.

The normalisation statistics confirm it: cube_quat x,y have std 0.09 in training (cube only yawed), but in every static deadlock state they are 0.24–0.71 (normalised 2.6–7.9), while the joint/eef/finger inputs are in range; the policy's arm output in those states is ≈0 regardless of the finger state. Since a cube is symmetric under 90° rotations, its tilt components carry no task information except the small (<15°) tilt of impaled cubes in the training environment, which does not occur with the target's stiff contact, so removing the x/y quaternion pathway (W0 columns 3 and 4 → 0) is a physically justified input-pathway edit. Offline check: with the edit, the frozen states (training ep57/65/89/22/84/86 final states, target ep15/16/18) should produce non-zero arm actions resembling the normal approach (positive joint-2/joint-4 commands to descend, gripper opening when the fingers are closed and the cube is 5 cm away), while actions in normal approach/closing/hold phases should change little; I will measure both.

```python
W0o = load_original('W0')
def with_quat_zero(scale=0.0):
    Wd = {n: load_original(n).copy() for n in ['W0','b0','W1','b1','W2','b2']}
    Wd['W0'][:,3] *= scale; Wd['W0'][:,4] *= scale
    return Wd
Wq = with_quat_zero(0.0)
def act_w(Wd, obs): return policy_act(Wd, np.atleast_2d(obs))
print('frozen states: original -> edited action')
for k,o in states.items():
    print(f'{k:22s} orig {act(o)[0].round(2)}\n{"":22s} edit {act_w(Wq,o)[0].round(2)}')
# how much do actions change over normal phases?
def action_change(Wd, mask, O, Aref, label):
    idx = np.where(mask)[0]
    a_new = act_w(Wd, O[idx]); da = a_new - Aref[idx]
    print(f'{label:30s} n={len(idx):6d} mean|da| arm={np.abs(da[:,:7]).mean():.3f} grip={np.abs(da[:,7]).mean():.3f} grip sign flips={ (np.sign(a_new[:,7])!=np.sign(Aref[idx,7])).mean():.3f}')
for k,m in ph.items(): action_change(Wq, m, Otr, Atr, 'TRAIN '+k)
action_change(Wq, np.ones(len(Otg),bool), Otg, Atg, 'TARGET all')
action_change(Wq, Stg, Otg, Atg, 'TARGET hold')
```