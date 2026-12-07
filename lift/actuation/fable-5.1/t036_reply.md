HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

The remaining early votes on the recorded target trajectories are self-reinforcing consequences of finger motion that the original dither-driven blips had already triggered (ep 2: at t=116 the state differs from its training match essentially only in the gripper state, swap → −0.23; the edited network votes negative at the earlier blip times), so they are not expected in closed loop; the hold-phase signed means imply at most a slight upward drift (harmless for success) and the training hold stays level. I consider the edit final: it is a targeted input-pathway edit of W0/b0 that stops the network from reading the five redundant joints' velocity/acceleration channels (which in the target plant carry only the slow limit cycle) and rescales the descent-joint velocity reading to the measured plant-gain ratio. I update the notes with these last checks and then stop.

```python
extra="""
## Final checks (runs 33-35)
- v1/v3 factor sweep 1.0-1.8: proxies change smoothly; 1.4 (= measured plateau ratio) in flat region. Both vel-zero and acc-zero parts needed (vel: hold open votes .144->.059 train; acc: target wrist saturation .19->.08).
- Descent commands remain saturated (a1>0.95: 0.92->0.93 target), lift a1/a3 keep sign, a7>0 in lift 0.88->0.90.
- Residual early votes on recorded target states (56) are self-reinforcing consequences of finger motion already started by the original dither blips (gripper_q swap -> negative); edited net votes negative at the earlier blip times (ep2 t=104-108).
- Hold signed means under edit: train a1 .003 a3 .010 ; target a1 -.018 a3 -.079 -> implied drift upward <= ~2 cm (harmless), restoring z-gains 9-11/m (a1).
- Final submitted edit = /work/edited (W0,b0) = /work/best_1, created in code run 30.
"""
open('/work/notes.md','a').write(extra)
Wc=current_weights(); W0o=load_original('W0')
changed_cols=np.where(np.abs(Wc['W0']-W0o).max(0)>0)[0]
print('W0 columns changed:', changed_cols, '| fraction of W0 entries changed %.3f | b0 max change %.3f'%((np.abs(Wc['W0']-W0o)>0).mean(), np.abs(Wc['b0']-load_original('b0')).max()))
print(open('/work/notes.md').read()[-600:])
```