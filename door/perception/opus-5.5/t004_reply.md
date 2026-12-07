HYPOTHESIS: In the target environment the observed handle position is corrupted: either per-step observation noise or a random per-episode offset of about 1 cm on handle_pos. The policy's reach/grasp, which relies on handle_to_eef, is misguided, so it misses the handle or grasps it late.

The training handle offset from the door body is exactly constant (xy radius 0.1118, z −0.025). In the target it varies by episode, by about ±1.6 cm in xy and ±0.8 cm in z. The variation has no consistent sign pattern, which looks like random perturbation rather than a fixed geometric change. The key question is whether this is per-step observation noise (jitter while the door is stationary) or a constant per-episode shift (a physically moved handle, or a sensor bias). I'll examine the time series of handle_pos − door_pos and handle_to_eef − (handle_pos − eef_pos) in the target over the first steps, before contact. If the offset jitters from step to step, it's sensor noise. If it's constant within an episode, it's a bias or physical displacement. I'll also check consistency: handle_to_eef should equal handle_pos − eef_pos, and door_to_eef should equal door_pos − eef_pos.

```python
o_tg = tg['obs']; o_tr = tr['obs']
for name,o in [('tr',o_tr[:20]),('tg',o_tg)]:
    off = o[:,:,3:6]-o[:,:,0:3]
    # step-to-step change in offset during first 30 steps
    dd = np.diff(off[:,:30],axis=1)
    print(name,'std of step diffs of handle-door offset (first 30 steps):', np.abs(dd).mean(axis=(0,1)).round(5))
    # consistency checks
    c1 = o[:,:,10:13]-(o[:,:,3:6]-o[:,:,49:52]); c2 = o[:,:,7:10]-(o[:,:,0:3]-o[:,:,49:52])
    print(name,'handle_to_eef consistency max', np.abs(c1).max().round(5), 'door_to_eef', np.abs(c2).max().round(5))
print('target ep0 offset first 10 steps:\n', (o_tg[0,:10,3:6]-o_tg[0,:10,0:3]).round(4))
print('train ep0 offset first 10 steps:\n', (o_tr[0,:10,3:6]-o_tr[0,:10,0:3]).round(4))
# other fields noise? compare door_pos jitter, eef pos vs joint pos consistency
for name,o in [('tr',o_tr[:20]),('tg',o_tg)]:
    print(name, 'door_pos step diff mean', np.abs(np.diff(o[:,:30,0:3],axis=1)).mean().round(6), 'handle_qpos first steps', o[0,:5,13].round(4), 'hinge', o[0,:5,6].round(4))
```