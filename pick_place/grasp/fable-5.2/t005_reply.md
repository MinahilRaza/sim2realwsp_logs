HYPOTHESIS: The target gripper closes and opens about 3x slower (fingers limited to about 1.2 mm per step each, versus about 3.7 mm in training), while the arm starts lifting on its usual schedule, so the hand rises before the fingers have reached the carton and the grasp is missed or the carton is knocked over.

The grasp-aligned table confirms the mechanism: after the close command the target opening shrinks at a steady 2.4 mm per step (79.8 → 49.6 mm takes 15 steps), while in training it reaches the carton width (37–56 mm) within 6–9 steps. The arm's height profile after the close command is nearly the same in both environments, so in failures such as seeds 0, 9, 10, 18 the hand has already risen 2–5 cm by the time the fingers pass the carton width, the fingers close on nothing (width goes to 13 mm or below) and the carton tips over (centre drops 47 mm). Target successes are cases where the close command happened to start earlier or the lift was slower. Since the policy is a stateless MLP, the lift must be triggered by observations, so I now need to find out what the lift depends on: finger opening, finger velocity, or carton-relative hand position. I will print a detailed matched timeline for one failure and then run counterfactual forward passes that change only gripper_qpos or gripper_qvel in recorded observations, to see whether the arm commands react to finger state at all. If the arm commands respond strongly to gripper velocity, recalibrating that input is a candidate fix; if they ignore the fingers, the lift needs a different coupling.

```python
j = 0; i = idx_tr[j]
print('seed 0, steps 66-100: env | t | actions(8) | width mm | eef xyz | milk xyz | milk_to_eef(3)')
for t in range(66, 100, 2):
    for nm, O, A, e in [('TR', O_tr, A_tr, i), ('TG', O_tg, A_tg, j)]:
        print(f'{nm} {t:3d} | {A[e, t]} | {finger_width(O[e, t])*1000:5.1f} | {O[e, t, ee]} | {O[e, t, mp]} | {O[e, t, 0:3]}')

# Which joints do the lifting? mean joint action in training during 'lift onset' windows (grasp first step .. +15)
pf = tr['phase_first_step']
win = []
for e in range(100):
    g = pf[e, 1]
    if g > 0 and tr['success'][e]:
        win.append(A_tr[e, g:g + 15].mean(0))
print('\ntrain mean action in the 15 steps after grasp onset:', np.mean(win, 0))
win = []
for e in range(100):
    g = pf[e, 1]
    if g > 0 and tr['success'][e]:
        win.append(A_tr[e, g - 15:g].mean(0))
print('train mean action in the 15 steps before grasp onset:', np.mean(win, 0))

# local linear model of eef z change from joint position change (data model, for interpreting actions)
dq = (O_tr[:, 1:, 14:21] - O_tr[:, :-1, 14:21]).reshape(-1, 7)
dz = (O_tr[:, 1:, 51] - O_tr[:, :-1, 51]).reshape(-1)
```