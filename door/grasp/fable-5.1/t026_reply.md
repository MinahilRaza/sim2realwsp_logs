HYPOTHESIS: the target gripper's finger actuator has a much lower force limit (free-motion tracking only ~20% slower, but it cannot hold the pull load or shove the lever aside), so grasp wedges and pull slips occur; a fix should make the policy's grasp independent of finger force—e.g. open the fingers before the lever enters the gap

Both fingers move identically in free motion in each environment (no gravity asymmetry) and the target's peak opening step is 0.0024 vs 0.0030 while closing speeds match, consistent with a force limit of only a few newtons that barely affects free motion but fails under the ~10–20 N grasp loads; so commanding "close" harder cannot add holding force, and the policy must avoid needing it. The wedge happens because the fingers open while the lever is already inside finger 1's opening path (hy≈−0.03 to −0.04 at opening). I will check the episodes that opened earlier (target 19 at 9.4 cm, 17 at 6.4 cm; training episodes with dist-at-open > 0.07) to see whether an early opening avoids finger-1 blocking and how the handle/arm behave, which tells me whether "open earlier" is a viable robust strategy.

```python
def approach_detail(o,a,label):
    q0=o[:,60]; d=np.linalg.norm(o[:,10:13],axis=1)
    t_open=np.argmax((q0>0.005)&(np.arange(500)>25))
    print(label, 't_open',t_open,'dist',round(d[t_open],3))
    for t in range(t_open-4, t_open+40, 4):
        print(f'   {t:3d} q0 {q0[t]:.4f} q1 {o[t,61]:+.4f} a7 {a[t,7]:+.2f} dist {d[t]:.3f} hx,hy,hz {np.round(o[t,10:13],3)} handle {o[t,13]:+.3f} eefz {o[t,51]:.3f}')
approach_detail(tg['obs'][19],tg['actions'][19],'TARGET 19 (early open)')
approach_detail(tg['obs'][17],tg['actions'][17],'TARGET 17')
early=np.where(S_tr[:,1]>0.07)[0]; print('train eps with dist-at-open>0.07:', early, 'success', tr['success'][early])
approach_detail(tr['obs'][early[0]],tr['actions'][early[0]],f'TRAIN {early[0]} (early open)')
```