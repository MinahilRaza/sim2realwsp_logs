HYPOTHESIS: The target changes the finger-handle contact, e.g. lower finger/handle friction or stiffer finger contact, not the force needed to turn the handle. When the policy does engage the handle as in training, the handle turns just as fast, but in most target episodes the fingers do not engage it the same way. The gripper then sits about 3 cm off, its fingers are never deflected, and the policy's turning drive collapses.

Three results change my earlier view:
- **Turn rate:** the two target successes turn the handle at 0.011-0.015 rad/step with training-like actions, the same as training. So active turning does not need much more force in the target.
- **Finger deflection:** during turning, training fingers are deflected by the handle 86% of the time (asymmetry above 2 mm), target fingers 0.7% of the time. The finger-handle contact itself differs.
- **Gripper:** it behaves as a slow sign-integrating position controller (about 0.0004 m/step of width). So narrower fingers mean the policy closed them, not that contact squeezed them.

Now I will look at where the gripper sits relative to the handle, as the 3D handle_to_eef components and finger width over the engagement phase (steps 15-90). I will do this for matched episodes and averaged over turning states. That shows how the engagement geometry differs, e.g. the fingers riding above the lever instead of straddling it. A consistent offset along one axis, such as the eef ending up higher or further out, would show what the policy has to compensate for.

```python
for name,o,mk in [('train',otr,mtr),('target',otg,mtg),('target succ',otg[[1,19]],mtg[[1,19]])]:
    v=o[mk][:,S('handle_to_eef_pos')]; dv=o[mk][:,S('door_to_eef_pos')]
    print(f'{name:12s} turning handle_to_eef mean {v.mean(0).round(3)} sd {v.std(0).round(3)} | door_to_eef mean {dv.mean(0).round(3)}')
for e in [0,3,13]:
    for name,o in [('tr',otr),('tg',otg)]:
        t=np.arange(14,95,8)
        v=o[e,t][:,S('handle_to_eef_pos')]
        print(f'ep{e} {name} hq',o[e,t,hq].ravel().round(2),' w',width(o)[e,t].round(3))
        print(f'        h2e x',v[:,0].round(3),'\n        h2e y',v[:,1].round(3),'\n        h2e z',v[:,2].round(3))
```