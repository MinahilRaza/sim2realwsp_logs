HYPOTHESIS: the target pot is larger (handles 2.8 cm higher and 1.4 cm farther out). In failing target episodes the grippers end up about 2 cm above and 4-6 cm inboard of the handle point and never close on the bar. The policy either reaches for the training geometry or collides with the bigger pot/handle.

The closest approaches in failing target episodes have a consistent signature. The gripper-to-handle vector has z ≈ -0.02 (gripper above the handle) and a large inward component (robot0 y ≈ -0.04 to -0.06), while the same seeds in training get within 1-3 cm. Successful target episodes reach within 1 cm with z ≈ 0. Next I'll trace a failing seed (9) and a successful seed (13) step by step against training: eef position relative to the handle, eef height, gripper command, finger opening and joint velocities. The aim is to see whether the arm stalls (blocked by contact) or deliberately stops at the wrong place. If the arm stalls with non-zero commanded motion, the cause is a collision with the larger pot. If the policy's own actions go to zero at the wrong place, it is a geometry and observation-interpretation issue.

```python
def trace(O,A,P,eps,r,steps):
    g=g2h(O,r); eef = O[:,54:57] if r==0 else O[:,104:107]; gq = O[:,65:67] if r==0 else O[:,115:117]
    jv = O[:,40:47] if r==0 else O[:,90:97]
    ga = A[:,7] if r==0 else A[:,15]
    arm = A[:,0:7] if r==0 else A[:,8:15]
    for t in steps:
        print(t, 'g2h',g[t].round(3),'eefz',round(eef[t,2],3),'grip_a',round(ga[t],2),'gq',gq[t].round(3),'|jv|',round(np.linalg.norm(jv[t]),2),'|a|',round(np.linalg.norm(arm[t]),2), 'ph',P[t].astype(int))
e9 = list(seeds_tg).index(9)
print('TARGET seed 9 robot0'); trace(O_tg[e9],A_tg[e9],tg['phases'][e9],None,0,range(0,80,5))
print('TRAIN seed 9 robot0'); trace(O_tr[9],A_tr[9],tr['phases'][9],None,0,range(0,80,5))
```