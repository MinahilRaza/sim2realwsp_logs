HYPOTHESIS: the target's change is in the contact or grasp physics (probably cube properties such as friction or mass). The policy's joint_acc and joint_vel inputs are the most sensitive channels: zeroing joint_acc changes a7 by 0.27 and the arm actions by 0.21 on average. So contact transients in those channels perturb the closing decision and the grip level.

One thing contradicts a pure-contact story. Ep 19 diverges at step 63 with the gripper 6 cm above the cube and fingers open, so there can be no cube contact. To separate "event" divergence from gradual or chaotic growth, I'll print the max normalised difference over time for a few episodes in the 40–110 step window, together with the arm's speed and whether the cube had moved.

```python
def mtrace(e, lo, hi, step=1):
    out=[]
    for t in range(lo,hi,step):
        d = normalize(O_tg[e,t])-normalize(O_tr[e,t])
        out.append(np.abs(d).max())
    return np.array(out)
for e in [19, 4, 12, 1, 6]:
    m = mtrace(e, 40, 110)
    print(e, 'max norm diff t=40..109 (log10):')
    print(np.round(np.log10(m+1e-9),1))
# ep19 state: eef z and cube pos change
e=19
print('ep19 eef z', O_tr[e,50:75:2,47].round(3))
print('ep19 cube dz', (O_tg[e,50:75:2,2]-O_tr[e,50:75:2,2]).round(6), 'cube z', O_tr[e,50:75:6,2].round(4))
print('ep19 a diff', np.abs(A_tg[e,50:75]-A_tr[e,50:75]).max(1).round(4))
```