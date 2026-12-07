HYPOTHESIS: The target gripper's finger force limit is much lower, which makes the fingers open unevenly: finger 0, the one that meets the handle, stalls while finger 1 opens freely; the policy judges the gripper's opening almost entirely from finger 1, concludes it is open, and drives the arm forward, jamming finger 0 against the handle; the same misreading in the pull phase (finger 1 closes fully while finger 0 is forced wide open) leaves the pull weaker than intended.

Replacing the finger 1 reading with the mirrored finger 0 reading has two effects on recorded states. In target stuck states the commanded advance drops from +25.9 to +18.1 mm/step and a[7] moves further toward open, which is the right direction but only a 30% reduction in push. In the pull and hold phases, where finger 0 is more open than finger 1, the commanded pull rate rises (training pull 102 to 120, target pull 92 to 133, target hold 88 to 148) and the close command strengthens; the handle-turning component drops somewhat. So the policy appears to treat a more open gripper as an earlier stage of the pull and pulls harder, which may actually help the sagging failure. Before choosing between a plain re-reading, a correction active only when finger 0 lags, and an earlier gripper opening, I need to understand the second failure mode better. I will compare the pull and hold phases of target episodes with their training twins: commanded pull rate over time, hinge progress, and how the commanded pull depends on the finger readings in those states, with episode 1 in detail.

```python
def pull_trace(O, A, e, ts):
    out = a_out(W, O[e])
    return [(t, O[e,t,6], O[e,t,13], 1000*pull_rate(out[t]), 1000*turn_rate(out[t]), O[e,t,60], O[e,t,61], out[t,7]) for t in ts]
ts = [150,170,190,210,230,250,280,320,400,499]
for e in [1,16,10,0]:
    print(f'=== ep {e}: t | hinge handle pullcmd turncmd f0 f1 a7   (train | target)')
    a = pull_trace(To,Ta,e,ts); b = pull_trace(Go,Ga,e,ts)
    for ra,rb in zip(a,b):
        print(f' t={ra[0]:3d} | {ra[1]:.3f} {ra[2]:.3f} {ra[3]:+7.1f} {ra[4]:+7.1f} {ra[5]:.3f} {ra[6]:+.3f} {ra[7]:+.2f} | {rb[1]:.3f} {rb[2]:.3f} {rb[3]:+7.1f} {rb[4]:+7.1f} {rb[5]:.3f} {rb[6]:+.3f} {rb[7]:+.2f}')
# pull command vs hinge level, both envs (states with handle turned)
print('\nmean commanded pull rate (mrad/step) by hinge bin, states with handle>1.4')
for lo,hi in [(0.02,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.36),(0.36,0.395),(0.395,0.41)]:
    line = f' hinge [{lo},{hi}):'
    for name,O in [('train',To),('target',Go)]:
        m = (O[:,:,6]>=lo)&(O[:,:,6]<hi)&(O[:,:,13]>1.4)
        S = O[m]; 
        if len(S)>4000: S=S[np.random.RandomState(1).choice(len(S),4000,replace=False)]
        o = a_out(W,S); o1 = a_out(W, reroute_obs(S,1.0))
        line += f'  {name}: n={m.sum():5d} pull {1000*pull_rate(o).mean():+6.1f} (reroute {1000*pull_rate(o1).mean():+6.1f}) h2e-dist {np.linalg.norm(S[:,10:13],axis=1).mean():.3f}'
    print(line)
```