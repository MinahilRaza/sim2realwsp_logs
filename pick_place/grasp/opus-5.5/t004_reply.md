HYPOTHESIS: The target gripper is about 3x slower: finger speed saturates near 0.02 m/s versus about 0.06 m/s in training. The policy's timed sequence therefore starts moving the arm (lift) before the fingers have closed on the carton, and the grasp fails.

Run 3 showed that for the same commands the target fingers open and close at a nearly constant ~0.0206 m/s. The training fingers peak at ~0.063 m/s and finish opening in ~6 steps instead of ~18. Arm joints are identical at step 1, so the arm probably isn't affected, but I still need to check that it stays unaffected later. Next I'll trace one failure (seed 0) and its matched training episode around the grasp: eef height, carton pose, finger opening and a7. That will show whether the arm lifts or moves away before closure, or whether the policy dithers the gripper command. If target eef z rises while the fingers are still wider than the carton, that confirms the "lift before closed" mechanism.

```python
mp = F['milk_pos']; ep = F['eef_pos']; m2e=F['milk_to_eef_pos']
def trace(e, steps):
    print('seed', tg_seed[e], 'tg phases first', tg['phase_first_step'][e], 'tr phases first', tr['phase_first_step'][idx[e]])
    for t in steps:
        so, to = Otr[e,t], O_tg[e,t]
        print(f"{t:3d} | TR a7 {Atr[e,t,7]:+.2f} w {so[60]-so[61]:.4f} eef {so[49]:.3f} {so[50]:.3f} {so[51]:.3f} milk {so[7]:.3f} {so[8]:.3f} {so[9]:.3f} ph {tr['phases'][idx[e],t].astype(int)}"
              f" | TG a7 {A_tg[e,t,7]:+.2f} w {to[60]-to[61]:.4f} eef {to[49]:.3f} {to[50]:.3f} {to[51]:.3f} milk {to[7]:.3f} {to[8]:.3f} {to[9]:.3f} ph {tg['phases'][e,t].astype(int)}")
trace(0, list(range(40,200,5)))
```