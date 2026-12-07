HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers reach handle0 (missed or poor grasp), and the pot is later lost.

The per-episode counterfactual confirms that doubling the finger-velocity inputs moves the lift command at the first premature steps back to waiting (e.g. seed 79: +7,+15,+24 → -2,+4,+12 → -15,-6,+1 for ×1, ×2, ×3; seed 7: +8,+13,+16 → -6,+2,-5), though on recorded states where the arm is already rising the effect is partial because the arm's own motion feeds the lift. Before designing the edit, I want to know whether late failures (lifted successfully, then dropped: seeds 56, 72, 73, 79) are consequences of the poor initial grasp or a separate slow-gripper effect during the hold. I will print coarse late timelines for seeds 56 and 72: gripper command, finger gap, grasp flags, pot height, tilt and the handle offset, to see what precedes the drop.

```python
def late(e, t0, t1, step):
    print('seed',seeds[e],' t | a7 c0 gap0 g0 | a15 c1 gap1 g1 | potz tilt | d0(mm) | d1(mm) | lift0 lift1')
    for t in range(t0,t1,step):
        tt=min(t+1,499); O=obs_tg
        print(f"{t:3d} | {act_tg[e,t,7]:+.2f} {c0_tg[e,t]:+.1f} {(O[e,tt,65]-O[e,tt,66])*1000:5.1f} {int(ph_tg[e,t,2])} | {act_tg[e,t,15]:+.2f} {c1_tg[e,t]:+.1f} {(O[e,tt,115]-O[e,tt,116])*1000:5.1f} {int(ph_tg[e,t,3])} | {O[e,tt,2]-0.87:+.3f} {tilt_tg[e,tt]:5.1f} | {np.round(O[e,tt,13:16]*1000,0)} | {np.round(O[e,tt,16:19]*1000,0)} | {l0_tg[e,t]*1000:+4.0f} {l1_tg[e,t]*1000:+4.0f}")
late(14, 36, 76, 2)
late(14, 76, 330, 6)
```