HYPOTHESIS: The target carton is about 3.8 cm shorter, and the policy's anticipatory close fires at the training hand height, so it pinches the gable. A second failure mode exists: after a correct low grasp the policy sometimes opens again instead of lifting.

The traces confirm the gate mechanism. In seed 6 (success) the policy's early close at s ≈ +2 cm was undone by a reopen. The hand then sank to s ≈ −2.3 cm, closed, clamped at s ≈ −3.6 cm and lifted. The A2b gate removes exactly those early closes and leaves the later +1 commands untouched.

Seed 4 shows the second failure mode. After the reopen, the hand sank and closed at s ≈ −1.8 cm, and the clamp had the right body width (fw 0.044). But the hand did not rise, the policy commanded open at t116, the grasp was lost and the carton tipped. A height gate cannot fix this. To understand it, I will compare seed 4 (t104–128) with seed 6 (t84–112). For each step I will print relative carton position, intended hand motion and the gripper pre-activation. This shows whether the reopen is a "bad grasp, retry" reaction (large lateral offset) or a failure to start the lift.

```python
def trace2(e, t0, t1, every=2):
    ob = otg[e]
    a_, dp_ = intended(ob[t0:t1], W=Worig)
    rel_ = ob[t0:t1, O['milk_to_eef_pos']]
    fw_ = ob[t0:t1, ig0]-ob[t0:t1, ig0+1]
    ez_ = ob[t0:t1, iez]; mz_=ob[t0:t1, imz]
    ph = tg['phases'][e]
    print(f'--- target ep {e} seed {tg["seed"][e]} succ {tg["success"][e]}')
    print(' t    ez    mz    fw    relx   rely   relz   dpx(mm) dpy  dpz   g   ph')
    for k in range(0,t1-t0,every):
        t=t0+k
        print(f'{t:3d} {ez_[k]:.3f} {mz_[k]:.3f} {fw_[k]:.3f} {rel_[k,0]:+.3f} {rel_[k,1]:+.3f} {rel_[k,2]:+.3f} {dp_[k,0]*1e3:+5.1f} {dp_[k,1]*1e3:+5.1f} {dp_[k,2]*1e3:+5.1f} {a_[k,7]:+.2f} {"".join("X" if v else "." for v in ph[t,:4])}')
trace2(4, 104, 128)
trace2(6, 84, 104)
```