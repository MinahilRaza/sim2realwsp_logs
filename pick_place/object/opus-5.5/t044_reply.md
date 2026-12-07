HYPOTHESIS: The carton rests 1.85 cm lower in the target environment, either because it is shorter (same width, since the finger opening at grasp is unchanged at about 0.022 m per finger) or because the floor is lower. The policy grasps at nearly the same height relative to the carton in successes (2.7–3.8 cm above centre versus 5.2 cm in training). In failures it misses the grasp or grasps very late.

Finger openings while grasped match between environments (median about ±0.022 m), so the carton's width is unchanged and only its height or resting level differs. To tell a shorter carton from a lower floor I will check two things. First, the lowest eef_z the hand reaches: if the floor is lower, the fingers can go lower than in training. Second, the centre height of cartons that tip over: about 0.825 m for a 5 cm-wide carton on a floor at 0.80 m, but 0.806 m if the floor were 1.85 cm lower. I will also start characterising the failures (seeds 1, 4, 35, 39 never grasp) by comparing the hand height and gripper command over time with the matched training episode.

```python
def tilt(q):  # angle of carton z-axis from vertical
    R=Rr.from_quat(q.reshape(-1,4)).as_matrix()
    return np.degrees(np.arccos(np.clip(R[:,2,2],-1,1))).reshape(q.shape[:-1])
for name,D in [('train',tr),('target',tg)]:
    O=D['obs']
    tl=tilt(O[:,:,10:14]); z=O[:,:,9]
    print(name,'min eef_z per-episode pct', np.percentile(O[:,:,51].min(1),[0,10,50]).round(4),
          '| tipped(>70deg) milk z values pct', np.percentile(z[tl>70],[0,10,50,90]).round(4) if (tl>70).any() else None,
          '| n eps tipped', int((tl>70).any(1).sum()), '| upright resting z median', np.median(z[(tl<5)&(z<0.9)&(O[:,:,8]<0)]).round(4))
# failure trajectories
for s in [1,4,35,39]:
    i=list(seeds_tg).index(s)
    print('seed',s)
    for t in range(40,200,10):
        a=To[i,t]; b=Om[i,t]
        print(f" t{t} TG eef_z {a[51]:.3f} rel {np.round(a[49:52]-a[7:10],3)} grip {Ta[i,t,7]:+.2f} fq {a[60]:.3f} tilt {tilt(a[10:14][None])[0]:.0f} | TR eef_z {b[51]:.3f} rel {np.round(b[49:52]-b[7:10],3)} grip {Am[i,t,7]:+.2f} fq {b[60]:.3f}")
```