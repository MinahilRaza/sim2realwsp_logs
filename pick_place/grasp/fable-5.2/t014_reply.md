HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower), so closing and releasing lag the arm's unchanged schedule by 10–16 steps; grasps fail when the fingers have not been pre-closed during the approach (far cartons never pre-close: the gripper output stays at −1.4 to −0.2 until the firm close), and releases overshoot the compartment.

The regulator sweep shows two regimes. For far cartons the gripper output with fully open, still fingers stays negative during the whole approach and only crosses zero at the firm close, so there is no pre-closing at all; an added closing drive of about +0.8 to +1.0 in the approach would start closing 8–12 steps earlier there. For near cartons the output dithers around zero from about 20–25 steps before the firm close, with a weak dependence on opening (0.02–0.10 per mm), which yields 55–65 mm at arrival. However two near-carton target episodes (seeds 10 and 21) failed even though they were pre-closed (61.7 and 73.3 mm at the firm close), and in seed 10 the fingers passed the carton width without stopping. I need to understand those before choosing the fix, because they may reveal a second effect of the slow gripper (for example the arm reacting to the unusual finger readings). I will print detailed matched timelines for seeds 10 and 21 around the grasp, including the hand position relative to the carton in the gripper frame.

```python
def grasp_tl(seed, t0, t1, step=2):
    j = int(np.where(seeds_t == seed)[0][0]); i = idx_tr[j]
    print(f'\nseed {seed} (carton x={O_tr[i,0,7]:.3f} y={O_tr[i,0,8]:.3f}); train firm close {tc_tr[i]}, target firm close {tc_tg[j]}')
    print('   t | TRAIN a7pre width  rel(x,y,z) cm   eef z  milk dz mm  arm act a1,a3 | TARGET a7pre width  rel(x,y,z) cm   eef z  milk dz mm  a1,a3')
    for t in range(t0, t1, step):
        a = O_tr[i, t]; b = O_tg[j, t]
        print(f'{t:4d} | {Z_tr[i,t,7]:+5.2f} {finger_width(a)*1000:5.1f}  ({a[0]*100:+5.1f},{a[1]*100:+5.1f},{a[2]*100:+5.1f}) {(a[51]-0.8)*100:5.1f} {(a[9]-O_tr[i,0,9])*1000:+6.1f}  {Z_tr[i,t,1]:+5.1f},{Z_tr[i,t,3]:+5.1f}'
              f' | {Z_tg[j,t,7]:+5.2f} {finger_width(b)*1000:5.1f}  ({b[0]*100:+5.1f},{b[1]*100:+5.1f},{b[2]*100:+5.1f}) {(b[51]-0.8)*100:5.1f} {(b[9]-O_tg[j,0,9])*1000:+6.1f}  {Z_tg[j,t,1]:+5.1f},{Z_tg[j,t,3]:+5.1f}')

grasp_tl(10, 36, 80)
grasp_tl(21, 24, 70)
```