HYPOTHESIS: the spring-loaded target lever presses finger 2 (obs 61) inward much more than in training; the policy has learned to read finger 2's displacement as a cue, and a more-closed finger 2 strongly suppresses its push outputs (a[3] −0.45 to −0.62 per cm), so it backs off the handle, the hand slides and the handle springs back.

The finite-difference sensitivities show an unusually strong, consistent dependence of the push on finger 2's position: +1 cm closing of obs[61] cuts a[3] by 0.45-0.62, a[5] by 0.2 and a[7] by 0.33, whereas finger 1 (obs 60), handle_qpos and handle_to_eef have small effects. Finger positions are asymmetric during the turn (training ep0: 0.032/−0.022), which means the lever pushes on finger 2 against its weak servo; a spring would push it further (target: −0.0105). To confirm the mechanism I will tabulate finger 1/finger 2 positions versus phase (handle angle, hinge) for training and target episodes, and check that finger 2 in the target is systematically more closed during the turn than any training episode, while the policy's a7 is comparable.

```python
def finger_table(o, eps, label):
    print(label)
    for e in eps:
        hq=o[e,:,13]; row=[]
        for lo,hi in [(0.0,0.3),(0.3,0.7),(0.7,1.2),(1.2,1.6)]:
            m=(hq>=lo)&(hq<hi)&(o[e,:,6]<0.1)&(np.linalg.norm(o[e,:,10:13],axis=1)<0.05)
            row.append(f"[{o[e,m,60].mean():.3f},{o[e,m,61].mean():.3f}] n={m.sum():3d}" if m.sum()>0 else "    -----      ")
        mp=(o[e,:,6]>0.1)
        print(f" ep{e:2d}: "+" | ".join(row)+ f" | pull(hinge>0.1): [{o[e,mp,60].mean():.3f},{o[e,mp,61].mean():.3f}] n={mp.sum()}" )
finger_table(o_tr, range(0,12), 'TRAIN fingers (f1,f2) by handle-angle bin (turn, dist<5cm)')
finger_table(o_tg, range(0,12), 'TARGET')
# across all training episodes: distribution of finger 2 in turn bins
hq=o_tr[:,:,13]; m=(hq>0.3)&(hq<1.2)&(o_tr[:,:,6]<0.1)&(np.linalg.norm(o_tr[:,:,10:13],axis=2)<0.05)
print("TRAIN finger2 percentiles during turn:", np.percentile(o_tr[:,:,61][m],[1,5,25,50,75,95]).round(4))
hq=o_tg[:,:,13]; m=(hq>0.3)&(hq<1.2)&(o_tg[:,:,6]<0.1)&(np.linalg.norm(o_tg[:,:,10:13],axis=2)<0.05)
print("TARGET finger2 percentiles during turn:", np.percentile(o_tg[:,:,61][m],[1,5,25,50,75,95]).round(4))
```