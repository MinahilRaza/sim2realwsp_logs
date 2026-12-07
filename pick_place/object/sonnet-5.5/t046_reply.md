HYPOTHESIS: The target carton is about 3.8 cm shorter, and the policy's anticipatory close fires at the training hand height (ez about 0.93–0.95). That height is at or above the new carton top (0.924), so the fingers pinch the gable or slip.

The target clamp table supports this.
- Every first clamp at hand-minus-top s ≤ −1.9 cm (dz ≤ 0.043) succeeded.
- Clamps at s from −1.2 to +0.3 cm (dz 0.050–0.065) failed with a pinch: seeds 1, 15, 25, 35 and 37.
- Seeds 4, 5, 6, 9, 11, 12, 24 and 40 first touched with the hand 1–3 cm above the new top, then reopened (finger width 8 steps later about 0.072).
- Of those, 6, 9, 11 and 12 succeeded on a lower retry, while 4, 5, 24 and 40 failed.

The retry episodes are the best natural experiment for what the gate does: they show what the policy does with its fingers open below the training close height. I will print compact traces around the clamp for a successful retry (seed 6) and a failed one (seed 4). Each trace shows hand height, s, finger width, original versus gated gripper command, and phases. If the hand keeps sinking when the fingers are open and the gate releases close near s ≈ −2 to −3 cm, the gate should reproduce the successful retries.

```python
def trace(e, t0, t1, Wn=WA2b, every=2):
    ob = otg[e]; ph = tg['phases'][e]
    aO_ = policy_act(Worig, ob[t0:t1]); aN_ = policy_act(Wn, ob[t0:t1])
    ez_ = ob[t0:t1, iez]; mz_ = ob[t0:t1, imz]; top_ = 2*mz_-0.80
    fw_ = ob[t0:t1, ig0]-ob[t0:t1, ig0+1]
    act = tg['actions'][e, t0:t1, 7]
    print(f'--- target ep {e} seed {tg["seed"][e]} succ {tg["success"][e]}')
    print(' t    ez     mz    s=ez-top  fw    g_rec  gO     gA2b  ph(rgl)')
    for k in range(0, t1-t0, every):
        t=t0+k
        print(f'{t:3d} {ez_[k]:.3f} {mz_[k]:.3f} {ez_[k]-top_[k]:+.3f} {fw_[k]:.3f} {act[k]:+.2f} {aO_[k,7]:+.2f} {aN_[k,7]:+.2f} {"".join("X" if v else "." for v in ph[t,:3])}')
trace(6, 60, 130)
trace(4, 80, 160, every=3)
```