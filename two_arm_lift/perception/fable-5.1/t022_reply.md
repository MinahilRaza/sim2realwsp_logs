HYPOTHESIS: the target environment perturbs only the observed pot position (constant +0.99 cm world-x bias plus 3 mm white noise, propagated to the handle and gripper-to-handle fields); the bias makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar.

The bias enters mainly through the gripper-to-handle x inputs (shift norms 0.69/0.71) and pot_pos x (0.42) and is distributed over many first-layer units (80 units explain 87% of the action change), so a per-unit edit would not be cleaner than the exact input-offset compensation. As a last robustness consideration for the training environment (where the compensated policy effectively sees the pot 1 cm to −x and robot0 commands ~1 mm/step more descent), I check in the training data how grasp success at close onset depends on the grip-site height relative to the bar, binned, to confirm that "slightly lower" is at least as safe as the training policy's own distribution and that only "too high" fails. Then I finalize the notes.

```python
d = df[(df.env=='train')]
d = d.assign(zbin=pd.cut(d.z*100, bins=[-4,-2,-1,-0.5,0,0.5,1,2,4]))
print(d.groupby(['rob','zbin'],observed=True).agg(n=('grasp15','size'), grasp_rate=('grasp15','mean')).round(2).to_string())
# across-bar tolerance too
d = d.assign(abin=pd.cut(d.across*100, bins=[-8,-4,-2,0,2,4,8]))
print(d.groupby(['rob','abin'],observed=True).agg(n=('grasp15','size'), grasp_rate=('grasp15','mean')).round(2).to_string())
with open('/work/notes.md','a') as f:
    f.write("- run 20: bias re-estimated on 500 static samples: (0.0099,-0.0001,0.0000) s.e. 0.0001; per-episode spread = noise averaging; no dependence on yaw/position -> fixed world-frame sensor offset.\n- run 21: bias enters mainly via g2h0_x, g2h1_x (norm .69/.71) and pot_pos_x (.42); effect distributed over ~80 h0 units.\n- CURRENT BEST: Fix A (b0 shift) in /work/edited and /work/best_1.\n")
```