HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency, which turns the policy's fast velocity-feedback chatter into a slow, lightly damped oscillation during contact. I suspect this oscillation, together with the halved corrective torque, lets the hand tilt and slip along the lever (posture drift about 1.45 times training), so in failing episodes the policy stalls just before the latch.

The gripper check refuted the gripper-integrator idea. Finger position does not follow the running sum of sign(a7) (correlation −0.19 and −0.15 in two episodes). At handle 0.6 and 1.0 the finger opening is about the same in all groups (0.03–0.04). The gripper sign balance only turns negative (−0.25) in the [1.0, 1.13) phase, after the drift has started. So the gripper is a consequence, not the cause.

The main open question is whether the drift is driven by the latency oscillation (rectified "walking" of a vibrating hand in contact) or simply by the halved static stiffness. Next I will measure the amplitude of the 6–12-step oscillation in actions and joint velocities during the turn (handle 0.3–1.0) for training, target successes and target failures. I will correlate it with each episode's posture drift at handle 1.0. Larger oscillation in failures, with a clear correlation, would favour damping the policy's velocity feedback as the causal fix. Equal oscillation would point to restoring action strength instead.

```python
from scipy.signal import butter, filtfilt
bb, aa = butter(2, [1/12, 1/6], btype='band', fs=1.0)   # period 6..12 steps
def osc_stats(O, A, e, lo=0.3, hi=1.0):
    hq = O[e,:,13]; ta = first(hq>lo); tb = first(hq>hi)
    if ta<0 or tb<0 or tb-ta<20: return None
    af = filtfilt(bb, aa, A[e,:,:8], axis=0)[ta:tb]
    vf = filtfilt(bb, aa, O[e,:,35:42], axis=0)[ta:tb]
    return af.std(0), vf.std(0), tb-ta
def drift(e):
    _, q1, _ = q_at(O_tg, e, 1.0); _, q0, _ = q_at(O_tr, e, 1.0)
    return q1 - q0
rows=[]
for name,O,A,eps in [('train',O_tr,A_tr,[e for e in range(20) if S_tr[e]]),('tg succ',O_tg,A_tg,succ),('tg fail',O_tg,A_tg,fails)]:
    st = [osc_stats(O,A,e) for e in eps]; st=[s for s in st if s is not None]
    aS = np.mean([s[0] for s in st],0); vS = np.mean([s[1] for s in st],0); L = np.mean([s[2] for s in st])
    print(f'{name:8s} band-std actions {aS}  joint vel {vS}  turn len {L:.0f}')
# per-episode correlation in target: oscillation amplitude vs drift along q1, q5
oa=[]; dr=[]; ee=[]
for e in succ+fails:
    s = osc_stats(O_tg,A_tg,e)
    if s is None: continue
    oa.append(s[0][:7].mean()); dr.append(drift(e)[[0,1,2,5]]); ee.append(e)
oa=np.array(oa); dr=np.array(dr)
print('eps', ee); print('osc amp', np.round(oa,3)); print('drift q1', np.round(dr[:,1],3))
print('corr(osc amp, drift q0,q1,q2,q5):', np.round([np.corrcoef(oa, dr[:,k])[0,1] for k in range(4)],2))
```