HYPOTHESIS: In the target environment the policy keeps the reference generator moving near the goal: its arm actions oscillate. The oscillation is sustained by the slower, staler real command path (10 Hz SDK trajectories, real-arm response of ~0.13 s to 50% for 0.2 s commands), which the policy's near-goal feedback was not tuned for.

The tracking analysis showed that on the robot the reference is almost never still. Only 0–5 steps per rollout have all reference joint speeds below 0.2 rad/s, while training has long still phases. So the policy is actively commanding a moving target throughout the hold phase, and the residual tracking error is dominated by that motion. Next I will compare the policy's arm actions after first `near` between training and target. For each joint I will compute the standard deviation of the action and of the reference velocity, and find the dominant oscillation frequency in the target action traces with an FFT. The joints with the largest target/training ratio are the ones to examine inside the network. A clear peak at 1–3 Hz would fit a delay-induced limit cycle.

```python
def after_near_actions(D, e, logs_k=None):
    L=int(D['length'][e]); d,v=dist_speed(D,e)
    n0=int(np.argmax(d<0.05)); a=D['actions'][e,n0:L,:6]
    return a, n0
print('per-joint action std after near')
for e in [1,2,3,4,5,6]:
    a,n0=after_near_actions(tr,e); print('TR',e, np.round(a.std(0),3), ' mean |da|', np.round(np.abs(np.diff(a,axis=0)).mean(0),3))
for e in [1,2,3,5,6,7,9,10,11]:
    a,n0=after_near_actions(tg,e); print('TG',e, np.round(a.std(0),3), ' mean |da|', np.round(np.abs(np.diff(a,axis=0)).mean(0),3))
# FFT of target actions after near
from numpy.fft import rfft, rfftfreq
for e in [1,2,5,6,9,10,13,14,17,18]:
    a,n0=after_near_actions(tg,e); a=a[20:]; a=a-a.mean(0)
    f=rfftfreq(len(a), 0.0218); P=np.abs(rfft(a,axis=0))**2
    pk=[f[np.argmax(P[1:,j])+1] for j in range(6)]
    print('TG',e,'peak freq per joint (Hz)',np.round(pk,2), 'power share of top joint', np.round(P.sum(0)/P.sum(),2))
```