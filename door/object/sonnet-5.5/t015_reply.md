In the target, handle velocity at 0.5-1.0 rad is about 0.0005-0.0009 rad/step, against 0.013 in training. That is roughly 15-25 times slower. The policy's own arm commands are also much smaller there: mean |a| is 0.32 against 0.52, and 2.5% of actions are saturated against 20%. Joints 2 and 3 are pushed at 0.2-0.35 rather than 0.5-0.9. Another clue is that many target episodes finish with the handle near 0.115 rad, suggesting a return-spring rest or a bounce. In training the failed episode 11 keeps its handle at 0.78 rad with open fingers, so the training handle holds its angle when released. I'll now look at how the handle behaves after the gripper lets go in the target, and the finger state. That should show whether it is a spring or friction, and how the stall arises.

```python
for e in [2,5,9]:
    print('ep',e)
    for t in range(130,260,8):
        print(t, 'h=%.3f hg=%.3f d=%.3f grip=%.3f a7=%.2f |a|=%.2f  hvel=%.4f'%(O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13]),O_tg[e,t,60],A_tg[e,t,7],np.abs(A_tg[e,t,:7]).mean(), O_tg[e,min(t+1,499),13]-O_tg[e,t,13]), 'h2e',O_tg[e,t,10:13])
# train failure ep 11: handle after release
e=11
print('train ep11')
for t in range(100,260,12):
    print(t, 'h=%.3f hg=%.3f d=%.3f grip=%.3f a7=%.2f |a|=%.2f'%(O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tr[e,t,60],A_tr[e,t,7],np.abs(A_tr[e,t,:7]).mean()))
# final handle values across target episodes with hgfin ~0
print(np.round([O_tg[e,-1,13] for e in range(20)],3))
```