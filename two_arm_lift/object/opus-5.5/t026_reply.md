HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out); its mass is roughly unchanged, since the vertical holding command is the same (27/14.5 mm in both). The policy's approach descent is open-loop in height, so the fingertips land on the taller rim (jam, no grasp). The lift raises the handles to about the same absolute height as in training, so the bottom ends ~3 cm lower (median rise 11.9 vs 15.0 cm) and close to the 10 cm threshold.

The lift comparison supports a geometric cause for the low hold. Final rise is 3.1 cm lower in target, almost exactly the 2.8 cm extra handle height. The vertical holding command is identical, which argues against a much heavier pot, though the target lift is somewhat slower and the shoulder actions somewhat larger. For the approach, any fix must change how far or how fast the arm descends relative to its outward progress, because the descent ignores object height. To design the change I need to know whether the descent stops at the handle because of the network's own computation or because of contact. I'll roll the original policy on the free-space model from the 20 training start states and compare the predicted relative path (out, up) and the inboard-pad rim clearance with the recorded training data. A model descent that continues below the handle would mean the stop comes from contact. A model that stops near the handle would show the network itself controls the final height.

```python
def pads_from_traj(traj, r):
    return pads_potframe(traj, r)*100
def rim_metric_traj(traj, r, s1=40):
    pads = pads_potframe(traj[:, :s1], r)*100
    inner = pads[..., 0].argmin(-1)
    ip = np.take_along_axis(pads, inner[...,None,None].repeat(3,-1), axis=2)[:,:,0]
    inrim = (ip[...,0] > -10.5) & (ip[...,0] < -7.5)
    return np.where(inrim, ip[...,2], np.inf).min(1)
trajR, _ = rollout_fn(lambda o: policy_act(Wo, o), Ro[:,0], 40)
trajT0 = res['orig'][0]
trajT0b, _ = rollout_fn(lambda o: policy_act(Wo, o), To[:,0], 40)
for r in [0,1]:
    print(f'robot{r} relative (out, lat, up) median: TRAIN recorded | TRAIN model | TARGET model')
    for s in [10,20,25,30,35,40]:
        print('  s',s, np.median(pot_frame(Ro,r)[:,s]*100,0).round(1), np.median(pot_frame(trajR,r)[:,s]*100,0).round(1), np.median(pot_frame(trajT0b,r)[:,s]*100,0).round(1))
    mr = rim_metric_traj(trajR, r); mt = rim_metric_traj(trajT0b, r); mrec,_ = rim_crossing_stats(Ro, r, 40)
    f = lambda m: (np.median(m[np.isfinite(m)]).round(2) if np.isfinite(m).any() else None, np.isfinite(m).mean())
    print('  rim metric median (frac entering): train rec', f(mrec), ' train model', f(mr), ' target model', f(mt))
```