HYPOTHESIS: the target's +1 cm world-x bias on the observed pot/handle position (plus 3 mm white noise) makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops 1–2 cm above the handle bar and misses the grasp; robot1's response to the same bias is a pure lateral shift, so it still grasps.

The noise is stationary (first-difference std ≈ 4.3 mm ≈ √2·3 mm throughout the episode, vs <1 mm in training), and the never-lifted episodes show the pot being pushed around (quaternion changes) rather than any drift in the perturbation. Before building the fix I want to understand the second failure group, the five target episodes that did lift/grasp but still failed (seeds 11, 12, 28, 30, 36): whether the pot was dropped (gripper reopened), tilted out of the grasp, or never raised to 10 cm, and whether the gripper commands in the hold phase are noisier/closer to zero than in training. This tells me whether a secondary noise-robustness edit (e.g. on the gripper outputs) is justified in addition to the bias compensation.

```python
for k,s in enumerate(seeds):
    if tg['success'][k] or tg['phase_first_step'][k][4] < 0: continue
    o=tg['obs'][k]; a=tg['actions'][k]; ph=tg['phases'][k]
    print(f"--- seed {s}: phases first {tg['phase_first_step'][k]}")
    for t in range(40, 500, 40):
        print(f" t{t:3d} potz {o[t,2]-0.0:.3f} tilt_quat {o[t,3:5].round(2)} grasp0/1 {int(ph[t,2])}{int(ph[t,3])} lift {int(ph[t,4])} a_grip0 {a[t-5:t+5,7].mean():+.2f} a_grip1 {a[t-5:t+5,15].mean():+.2f} fq0 {o[t,65]:.3f} fq1 {o[t,115]:.3f} g2h0 {o[t,13:16].round(3)} g2h1 {o[t,16:19].round(3)}")
# hold-phase gripper command stats
def hold_stats(data, ks):
    vals0=[];vals1=[]
    for k in ks:
        ph=data['phases'][k]; idx=np.where(ph[:,5])[0]
        if len(idx)>50: vals0.append(data['actions'][k][idx,7]); vals1.append(data['actions'][k][idx,15])
    v0=np.concatenate(vals0); v1=np.concatenate(vals1)
    return f"grip0 mean {v0.mean():.2f} p5 {np.percentile(v0,5):.2f} frac<0 {np.mean(v0<0):.3f} | grip1 mean {v1.mean():.2f} p5 {np.percentile(v1,5):.2f} frac<0 {np.mean(v1<0):.3f}"
print('train hold-phase gripper cmds:', hold_stats(tr, range(100)))
print('target hold-phase gripper cmds:', hold_stats(tg, range(20)))
```