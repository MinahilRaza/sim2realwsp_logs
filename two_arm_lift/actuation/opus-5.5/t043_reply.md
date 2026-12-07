HYPOTHESIS: Robot0's joint damping is about halved in the target environment, so robot0 overshoots and approaches its handle too fast, pushing the pot before both grasps.

The 14 units edit A repurposes are already the cheapest to freeze in each layer (ranks 0-9 out of 256, about 0.007-0.01 output change each). No unit is dead, so the roughly 0.04 side effect is the floor for any repurposing fix of this size. The larger known limit of A is clipping: when robot0's pre-clip command is far beyond ±1, subtracting K*v cannot pull it back below the clip, so no damping is added. This matters only if saturation is common where the failures happen, i.e. in the last few centimetres before the grasp, where the pot gets pushed. I will measure, in the target and training data, how often robot0's arm commands are saturated near its handle before grasping. I will also measure how much of the A correction survives the clip there, and the speeds involved. If commands near the handle are mostly unsaturated, A acts where it matters. If not, I need a remedy for the saturated region.

```python
ph_names = list(tg['phase_names'])
def near_stats(D, name, rmin=0.0, rmax=0.08):
    obs = D['obs']; ph = D['phases']
    d0 = np.linalg.norm(obs[..., OBS_FIELDS['gripper0_to_handle0']], axis=-1)
    g0 = ph[..., 2]
    # before first grasp0 onset
    first = D['phase_first_step'][:, 2]
    T = np.arange(500)[None, :]
    pre_g = T < np.where(first < 0, 500, first)[:, None]
    m = (d0 >= rmin) & (d0 < rmax) & pre_g
    po = pre_out(Wo, obs)[..., :7]; pc = pre_out(Wc, obs)[..., :7]
    v = obs[..., vsl]
    sat = (np.abs(po) > 1)[m]
    corr_eff = (np.clip(pc, -1, 1) - np.clip(po, -1, 1))[m]
    intended = (np.clip(s*po - K*v, -1, 1) - np.clip(po, -1, 1))[m]
    print(f'{name} d0 in [{rmin},{rmax}) pre-grasp: n={m.sum()}  sat frac/joint', np.round(sat.mean(0), 2))
    print('   |v| mean/joint', np.round(np.abs(v[m]).mean(0), 3), ' max', np.round(np.abs(v[m]).max(0), 3))
    print('   mean|A change| ', np.round(np.abs(corr_eff).mean(0), 3), ' mean|Kv|', np.round(np.abs(K*v[m]).mean(0), 3))
    # fraction of steps where velocity-feedback is lost because command still saturated
    lost = (np.abs(s*po - K*v) > 1)[m]
    print('   frac damping lost to clip', np.round(lost.mean(0), 2))
for D, nm in [(tg, 'target'), (tr, 'train')]:
    near_stats(D, nm, 0.0, 0.05); near_stats(D, nm, 0.05, 0.12)
```