HYPOTHESIS: The target gripper's command integrator is about 3.3x slower (finger target moves about 1.2 mm per step per finger instead of about 4 mm), which delays both the grip (about 10 extra steps to close from fully open onto the carton) and the release (about 17 instead of 5 steps to unwind the saturated close command before the fingers let go), while the arm keeps its training-speed schedule; the policy therefore lifts before it grips and overshoots the compartment before it releases.

The release timelines for seeds 4 and 17 show the second failure type clearly: the policy issues the open command at about the same point of the carry as in training, but the fingers stay at the carton width for another 17–18 steps (39.7 → 41.0 mm over 16 steps) while the hand keeps travelling at about 7 mm per step, so the carton is carried past the compartment edge (x < −0.095) and dropped outside the bin (final carton z = 0.02 m). In training the same command releases the carton about 5 steps later and it drops into the compartment. The long dead time before the fingers start to open, followed by the constant slow speed, fits a slower integrated gripper command (my remembered robosuite mechanism: command += speed × sign(a7), clipped to ±1), not a weaker or more damped actuator. So both failures are pure gripper delays relative to an unchanged arm schedule. Now I need to understand how the gripper command a[7] is computed over the episode, because some target successes started closing much earlier than their training twins. I will print the pre-clip gripper output and finger opening along the approach and carry for several matched episodes, and measure in training how many steps before the grasp and before the release the command changes sign.

```python
def pre_out(O):
    sh = O.shape[:-1]
    return policy_forward(W, O.reshape(-1, 64))[5].reshape(*sh, 8)

Z_tr = pre_out(O_tr); Z_tg = pre_out(O_tg)

def show(seed, t0, t1, step=2):
    j = int(np.where(seeds_t == seed)[0][0]); i = idx_tr[j]
    print(f'\nseed {seed}: t | TRAIN a7pre width relz(milk_to_eef z) eefz | TARGET a7pre width relz eefz')
    for t in range(t0, t1, step):
        print(f'{t:4d} | {Z_tr[i, t, 7]:+6.2f} {finger_width(O_tr[i, t])*1000:5.1f} {O_tr[i, t, 2]*100:5.1f} {(O_tr[i, t, 51]-0.8)*100:5.1f} | {Z_tg[j, t, 7]:+6.2f} {finger_width(O_tg[j, t])*1000:5.1f} {O_tg[j, t, 2]*100:5.1f} {(O_tg[j, t, 51]-0.8)*100:5.1f}')

show(2, 20, 76)
show(15, 30, 80)
show(9, 40, 90)
```