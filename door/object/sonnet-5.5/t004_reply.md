HYPOTHESIS: The target door or handle resists differently from training (a stiffer handle spring or heavier hinge friction), so the handle springs back before the door swings open, but this is unconfirmed.

Run 2 showed the handle turning to about 1 rad by t=150 in the target and then falling back, with the hinge staying near 0.05. In training the handle reaches 1.43 rad and the hinge opens past 0.3. The standardised-mean table mostly reflects door-open episodes having different arm poses, so it tells me little. I'll now check when matched episodes first diverge. Divergence only after contact would point to door or handle properties rather than robot or controller dynamics. I'll also print per-episode traces of the handle, hinge, reach distance and gripper to see the failure sequence.

```python
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for e in range(6):
    jd = np.abs(O_tg[e][:,f['joint_pos']]-O_tr[e][:,f['joint_pos']]).max(1)
    print(e, 'first joint div >1e-3 at', np.argmax(jd>1e-3),
          ' act diff first>1e-3:', np.argmax(np.abs(A_tg[e]-A_tr[e]).max(1)>1e-3),
          ' handle_qpos div:', np.argmax(np.abs(O_tg[e][:,13]-O_tr[e][:,13])>1e-3))
for e in [0,1,2,19]:
    print('ep',e, 'succ tg', tg['success'][e], 'tr', tr['success'][e])
    for t in range(40,300,20):
        print(t, 'TR h=%.2f hg=%.3f d=%.3f grip=%.3f a7=%.2f'%(O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tr[e,t,60],A_tr[e,t,7]),
              '| TG h=%.2f hg=%.3f d=%.3f grip=%.3f a7=%.2f'%(O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13]),O_tg[e,t,60],A_tg[e,t,7]))
```