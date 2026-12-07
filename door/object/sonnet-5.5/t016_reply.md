HYPOTHESIS: The target handle resists turning (an added return spring or friction), and because the policy's push comes from its learned velocity-driven commands it pushes too weakly to turn the handle past about 1 rad.

Run 8 showed that handle velocity at 0.5-1.0 rad is 15-25 times lower in the target. The policy's arm commands are also much smaller there, with mean |a| of 0.32 against 0.52. Many target episodes end with the handle near 0.115 rad, which suggests a spring return, whereas the training failure in episode 11 holds its angle when released. I'll now look at how the handle behaves after the gripper lets go in the target, and compare with the training failure. This should show whether the resistance is spring-like and how the stall develops.

```python
for e in [2,5,9]:
    print('ep',e)
    for t in range(130,260,8):
        print(t, 'h=%.3f hg=%.3f d=%.3f grip=%.3f a7=%.2f |a|=%.2f  dh=%.4f'%(O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13]),O_tg[e,t,60],A_tg[e,t,7],np.abs(A_tg[e,t,:7]).mean(), O_tg[e,min(t+1,499),13]-O_tg[e,t,13]), 'h2e',O_tg[e,t,10:13])
e=11
print('train ep11')
for t in range(100,260,12):
    print(t, 'h=%.3f hg=%.3f d=%.3f grip=%.3f a7=%.2f |a|=%.2f'%(O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tr[e,t,60],A_tr[e,t,7],np.abs(A_tr[e,t,:7]).mean()))
print(np.round([O_tg[e,-1,13] for e in range(20)],3))
```