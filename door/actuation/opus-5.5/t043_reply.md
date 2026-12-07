HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) and about 2 steps of action latency. Near the latch threshold (handle about 1.13 rad) the policy cannot push the handle through and switches to a pulling posture, so the door never unlatches.

My last reply had no HYPOTHESIS line, so this is the same block with the required header.

The previous run showed that the door starts opening once the handle passes 1.13–1.16 rad in both environments. All 9 failing target episodes stall at a handle angle of 1.03–1.16 with the hinge at about 0.04. In those episodes the gripper close command is on only 33–51% of the time, against about 72% in target successes and 85% in training.

I will print time courses around the stall for target episode 4 (fail), target episode 3 (success) and training episode 4. This shows whether the gripper opening and the stall come from arm chatter, from losing contact with the handle, or from a deliberate policy state. A deliberate switch would show up as the gripper going open while the arm actions stay saturated and steady. Contact loss would show up as handle_to_eef growing first.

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