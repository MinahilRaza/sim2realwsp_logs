HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the grip arrives about 7 steps late and the release about 13 steps late, and in the two recorded release failures the open command itself also came late in the carry, so the carton was far past the compartment when it was finally let go.

The landing analysis shows that in training the carton is released around x = 0.038, y = 0.098 while moving at about (−6.5, +7.5) mm per step and lands near the compartment centre (x −0.006 ± 0.032, y 0.169 ± 0.042). In the eight target successes the open command comes at a similar place (x 0.06–0.12, y 0.04–0.12) and the release 9–19 steps later at x −0.06 to +0.04, with the hand lowering while it waits, so the carton still lands inside (x −0.07 to +0.01). In the two failures (seeds 4, 17) the open command only came at x = −0.06 and −0.04, already past the centre, and the release 15–16 steps later was outside the compartment. So besides the unwinding lag, those episodes had a late trigger, and I need to see why and whether the carry-progress feature would have fired in time there. I will print the gripper pre-activation, the carry-progress feature and the carton state along the carry for seeds 4 and 17 and for two target successes, next to their training twins.

```python
phi_rel_tg = (H1_tg[:, :, U_REL] * SIG_REL).mean(-1)
phi_app_tr = H1_tr[:, :, U_APP].mean(-1); phi_app_tg = H1_tg[:, :, U_APP].mean(-1)

def carry_tl(seed, pre=36, post=4, step=3):
    j = int(np.where(seeds_t == seed)[0][0]); i = idx_tr[j]
    print(f'\nseed {seed}: TARGET (open cmd {to_tg[j]}, {"S" if tg["success"][j] else "F"})   |   TRAIN twin (open cmd {to_tr[i]})')
    print('  k | a7pre  phi_rel phi_app  carton(x,y,z)        eef z  width | a7pre  phi_rel phi_app  carton(x,y,z)        eef z  width')
    for k in range(-pre, post + 1, step):
        t = to_tg[j] + k; t2 = to_tr[i] + k
        a = O_tg[j, t]; b = O_tr[i, t2]
        print(f'{k:+4d}| {Z_tg[j,t,7]:+5.2f}  {phi_rel_tg[j,t]:+5.2f}  {phi_app_tg[j,t]:+5.2f}  ({a[7]:+.3f},{a[8]:+.3f},{a[9]:.3f}) {a[51]:.3f} {finger_width(a)*1000:5.1f}'
              f' | {Z_tr[i,t2,7]:+5.2f}  {phi_rel_tr[i,t2]:+5.2f}  {phi_app_tr[i,t2]:+5.2f}  ({b[7]:+.3f},{b[8]:+.3f},{b[9]:.3f}) {b[51]:.3f} {finger_width(b)*1000:5.1f}')

for s in [17, 4, 1, 5]:
    carry_tl(s)
```