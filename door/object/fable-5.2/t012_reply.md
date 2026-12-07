HYPOTHESIS: The target handle is harder to turn or hold than the training one (more joint resistance or less hand-lever grip), so the palm pushing with the same effort stalls and slides off the lever before the latch releases.

Run 11 gives the training handle's free behaviour: after a bump it returns part of the way in about 5 steps and then rests anywhere between about -0.04 and -0.09 rad, so the joint has substantial dry friction relative to its spring. Target has almost no hand-clear segments with a deflected handle (only episode 0, where the handle sits at 1.15 rad with the door part open, apparently held by the latch bolt against the frame). So I cannot compare free dynamics directly yet. I will look in detail at target failure episodes through the stall and the spring-back (handle angle, hand-lever gap, eef position in the handle frame, fingers, and arm action magnitudes) next to the matched training episode. This will show whether the hand is still pressing when the handle stops advancing (stall against resistance) or whether the hand has slid off first (grip loss), and how fast the handle returns once released.

```python
def detail(D, GAP, i, ts, nm):
    loc = eef_local(D, i); o = D['obs'][i]; a = D['actions'][i]
    print(f'--- {nm} ep {i}:  t | q  dq | hinge | gap(mm) | eef in handle frame | f1 f2 | arm actions a0..a6 | a7')
    for t in ts:
        print(f'{t:3d} q {o[t,13]:6.3f} dq {o[min(t+1,499),13]-o[t,13]:+.3f} h {o[t,6]:6.3f} gap {GAP[i,t]*1000:6.1f} loc {loc[t]} f {o[t,60]:.4f} {o[t,61]:.4f} a {np.round(a[t,:7],2)} {a[t,7]:5.2f}')
detail(TG, GAP_TG, 2, list(range(100, 216, 4)), 'target')
detail(TR, GAP_TR, 2, list(range(100, 190, 6)), 'train')
```