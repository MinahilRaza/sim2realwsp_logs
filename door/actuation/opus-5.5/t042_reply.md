The door starts opening once the handle passes 1.13–1.16 rad. This threshold is the same in both environments.

All 9 failing target episodes stall at a handle angle of 1.03–1.16, right at the latch threshold. The hinge creeps to about 0.04 but never opens. Training episodes cross 1.2 within about 10–15 steps of reaching 1.0. In failures the gripper close command is on only 33–51% of the time, against 69–75% in target successes and about 85% in training. At peak handle angle the handle sits about 2 cm above the grip site in failures, against about 1 cm in successes.

So failures happen at the final push through the latch, combined with a gripper that keeps opening. Next I will look at time courses around the stall for a failing target episode (4), a successful one (3) and matched training episode 4. The plan is to see whether the gripper opening is caused by the arm oscillation, losing contact with the handle, or a deliberate policy state. A deliberate gripper decision would point to an input-reading cause; arm chatter or contact loss would point to the dynamics.

```python
def tl(O, A, e, t0, t1, step=6):
    print(f'--- ep {e}  t  hq   hg   a7   gq    h2e_x  h2e_y  h2e_z | a0..a6')
    for t in range(t0, t1, step):
        print(f'{t:4d} {O[e,t,13]:5.2f} {O[e,t,6]:5.2f} {A[e,t,7]:+5.2f} {O[e,t,60]:.3f} {O[e,t,10]:+.3f} {O[e,t,11]:+.3f} {O[e,t,12]:+.3f} |',
              ' '.join(f'{x:+.2f}' for x in A[e,t,:7]))
print('TRAIN ep4'); tl(O_tr, A_tr, 4, 100, 180)
print('TARGET ep3 (success)'); tl(O_tg, A_tg, 3, 160, 280)
print('TARGET ep4 (fail)'); tl(O_tg, A_tg, 4, 170, 330)
```