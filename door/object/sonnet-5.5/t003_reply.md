The handle does turn in the target, to about 1 rad by t=150, but then it springs back and the hinge never opens. In training the handle reaches 1.43 and the door opens. The standardised-mean table is mostly an artefact of door-open episodes having different arm poses, so I'll ignore it. Next I'll check when matched episodes first diverge. Divergence before any contact would mean different robot or controller dynamics, while divergence only after contact would point to door or handle properties. I'll also look at per-episode handle and hinge trajectories.

```python
# divergence time between matched episodes
for e in range(6):
    dif = np.abs(O_tg[e]-O_tr[e]).max(1)
    jd = np.abs(O_tg[e][:,f['joint_pos']]-O_tr[e][:,f['joint_pos']]).max(1)
    first = np.argmax(jd>1e-3)
    print(e, 'first joint div >1e-3 at', first, ' act diff first>1e-3:', np.argmax(np.abs(A_tg[e]-A_tr[e]).max(1)>1e-3),
          'handle_qpos div', np.argmax(np.abs(O_tg[e][:,13]-O_tr[e][:,13])>1e-3))
# per-episode traces
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for e in [0,1,2,19]:
    print('ep',e, 'succ tg', tg['success'][e], 'tr', tr['success'][e])
    for t in range(40,300,20):
        print(t, 'TR h=%.2f hg=%.3f d=%.3f grip=%.3f a7=%.2f'%(O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tr[e,t,60],A_tr[e,t,7]),
              '| TG h=%.2f hg=%.3f d=%.3f grip=%.3f a7=%.2f'%(O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13]),O_tg[e,t,60],A_tg[e,t,7]))
```