HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing (pre-clip output +2.3 to +3.8) that only ends when the gripper is near/at the bar, so with the raised rim the fingertips reach rim level while the gripper is still over the pot wall, hook on it, and the arm wedges.

The pre-clip shoulder output stays far above saturation (+2.3 → +3.8) through the approach and only decays to zero at t≈30-45 when q2≈0.41-0.50 or when the gripper already rests on the bar; the perceived-q2 shift of 0.06 rad hardly changed it, so q2 is not the main variable ending the swing. I will now rank the input channels by their effect on the pre-clip shoulder output (out[1], out[9]) in the decay window (t=24-40) and in the saturated window (t=5-20), using finite differences scaled to each channel's training std. Knowing what the policy "waits for" to end the descent (e.g. the lateral g2h alignment or the eef height) tells me which input pathway I can shift so that the swing ends ~3 cm higher in the target; it would confirm the hypothesis if the decay is driven by lateral alignment/contact rather than by any height-related input.

```python
def sens_out(o, j, scale=0.2):
    base = pre_out(o[None])[0,j]; S=np.zeros(119)
    for i in range(119):
        o2=o.copy(); o2[i]+=scale*std[i]; S[i]=pre_out(o2[None])[0,j]-base
    return S
rng=np.random.default_rng(5)
for j,robot in [(1,0),(9,1)]:
    for lo,hi,label in [(5,20,'saturated'),(24,40,'decay')]:
        Ss=[]
        for _ in range(50):
            e=rng.integers(0,100); t=rng.integers(lo,hi); Ss.append(sens_out(O_tr[e,t],j))
        Ss=np.array(Ss); m=Ss.mean(0); ma=np.abs(Ss).mean(0); order=np.argsort(-ma)[:14]
        print(f'out[{j}] robot{robot} window {label}: top channels (signed mean, mean|.|) for +0.2std')
        print('   '+', '.join(f'{names[i]}:{m[i]:+.2f}/{ma[i]:.2f}' for i in order))
```