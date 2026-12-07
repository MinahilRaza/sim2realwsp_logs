HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. Robot0 therefore over‑speeds and overshoots during the reach. During the hold, the policy's own feedback oscillation grows, so contact is lost and the pot drops.

The labels show two failure types in the target:
- **Reach or grasp failures:** episodes 0, 5 and 19 never get a robot0 grasp; in 7, 9 and 10 robot1 never grasps. Episode 14 also fails in training.
- **Hold failures, where the pot was lifted and then dropped:** episodes 8 (success at step 136, then median pot height 0.10 m), 15 (success at 98) and 18 (success at 55, with a burst of robot0 speed, 90th percentile 0.39 rad/s).

Hold fidelity therefore matters as much as the reach. In training, the hold is bimodal: robot0 joint‑speed norm is either about 0.007 (still) or about 0.11 rad/s (a persistent policy‑driven oscillation). In failed target holds it rises to 0.16–0.37. I will now break this oscillation down by joint and spectrum in both environments. That shows which joints carry it and whether the frequency suggests a feedback loop that lost damping. If joints 1–3 carry most of the hold oscillation and it grows in the target, compensating those joints in the hold is essential. If joint 1 carries it, G1's lower joint‑1 gain may actually stabilise the hold rather than harm it.

```python
def hold_stats(D, eps_, t0=150):
    V = D['obs'][eps_, t0:, 40:47]
    rms = np.sqrt((V**2).mean(1))  # per episode per joint
    # dominant period via sign-change rate and autocorrelation lag-1
    ac1 = np.array([[np.corrcoef(V[e,:-1,j], V[e,1:,j])[0,1] for j in range(7)] for e in range(V.shape[0])])
    A = D['actions'][eps_, t0:, 0:7]; acr = np.array([[np.corrcoef(A[e,:-1,j], A[e,1:,j])[0,1] for j in range(7)] for e in range(A.shape[0])])
    return rms, ac1, acr
osc_tr = np.where(np.median(np.linalg.norm(tr['obs'][:,150:,40:47],axis=2),1) > 0.05)[0]
rms_tr, ac_tr, acr_tr = hold_stats(tr, osc_tr)
print('train oscillating holds n=%d' % len(osc_tr), 'rms per joint', rms_tr.mean(0).round(3), 'lag1 ac v', np.nanmean(ac_tr,0).round(2), 'lag1 ac a', np.nanmean(acr_tr,0).round(2))
for e_ in [1, 6, 8, 15, 18, 0]:
    rms_g, ac_g, acr_g = hold_stats(tg, [e_]); rms_t, ac_t, _ = hold_stats(tr, [e_])
    print('ep %2d tg rms' % e_, rms_g[0].round(3), 'ac v', ac_g[0].round(2), '| tr rms', rms_t[0].round(3))
# spectrum of joint velocity in oscillating train hold vs target holds (robot0, joint with max rms)
from numpy.fft import rfft, rfftfreq
fr = rfftfreq(350, d=0.05)
def spec(D, eps_, j):
    V = D['obs'][eps_, 150:, 40+j]; return (np.abs(rfft(V - V.mean(1, keepdims=True), axis=1))**2).mean(0)
for j in [0,1,2,3,5]:
    st = spec(tr, osc_tr, j); sg = spec(tg, [1,6,8,15,18,2,4,12,16,17], j)
    print('joint %d peak freq train %.2f Hz (power %.2f) target %.2f Hz (power %.2f)' % (j, fr[st.argmax()], st.max(), fr[sg.argmax()], sg.max()))
```