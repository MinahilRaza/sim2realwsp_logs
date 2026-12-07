HYPOTHESIS: robot0's joint damping is roughly halved in the target environment, so robot0 moves faster, overshoots and keeps oscillating (hold-phase joint speed doubles). It shoves and rotates the pot during reach/grasp (pot XY shift up to 8 cm in failures vs 2–5 cm in training), and destabilises the two-arm hold.

The pre-clip outputs of robot0 are mostly moderate: median |pre| 0.3–1.0, 75th percentile 0.5–1.5. Only the top quarter on some joints is well beyond saturation, so a velocity correction added inside the network would act most of the time. Robot0's joint speed in the target is 1.5x larger in steps 0–20 and 2x larger in steps 200–500 (0.041 vs 0.021 rad/s). That is consistent with less damping during the hold as well. Robot1's speed rises less, probably because of coupling through the pot. The pot is pushed much further in several failures (seeds 9, 10: 8 cm vs 2–4 cm). Next I will characterise each target failure over time: pot height at several steps, the share of the last 200 steps with each grasp, robot0 speed in the hold phase, and the dominant oscillation frequency of robot0's joints. This tells me whether failures are mainly "never got a two-arm grasp" (reach/grasp disturbance) or "lifted then dropped" (hold instability). Both modes tied to robot0 oscillation would confirm the damping hypothesis. Failures with no robot0 involvement would refute it, or point to a second change.

```python
names = list(tg['phase_names'])
def summarize(d, e):
    o = d['obs'][e]; ph = d['phases'][e]
    bottom = o[:,2] - 0.07 - 0.80   # pot centre minus half-height minus table
    h = [round(float(bottom[t]),3) for t in (50,100,200,300,400,499)]
    g0 = ph[300:,2].mean(); g1 = ph[300:,3].mean()
    v0 = np.abs(o[200:,40:47]).mean(); v1 = np.abs(o[200:,90:97]).mean()
    d0 = np.linalg.norm(o[300:,13:16],axis=-1).mean(); d1 = np.linalg.norm(o[300:,16:19],axis=-1).mean()
    return h, g0, g1, v0, v1, d0, d1
print('bottom-height estimate at step 0, train ep0:', tr['obs'][0,0,2]-0.07-0.8)
for e in range(20):
    for name,d in [('tr',tr),('tg',tg)]:
        h,g0,g1,v0,v1,d0,d1 = summarize(d,e)
        print('seed %2d %s %s h=%s g0=%.2f g1=%.2f |v|0=%.3f |v|1=%.3f d0=%.3f d1=%.3f' % (e, name, 'S' if d['success'][e] else 'F', h, g0, g1, v0, v1, d0, d1))
```