HYPOTHESIS: the stiff target contact makes imprecise grasps fail (wedge, push-out, asymmetric high grasp) and after a loss the OOD cube quaternion freezes the policy; in the asymmetric grasp of ep6 the policy's arm output is a sign-alternating chatter with zero mean, so it neither lifts nor releases.

First-attempt statistics show the target's approach precision equals training (offset at close ≈ 1.1 cm in both) but 4/20 target first attempts fail versus 4/100 in training; diagonal yaws (45–60°) are the weakest even in training (73% success), consistent with pop-outs. To understand the ep6 stall I will print the per-step joint actions and joint velocities over a window of the ep6 target hold to see whether the arm command alternates sign step to step (velocity-feedback limit cycle) and compare the same statistics (lag-1 autocorrelation of actions, mean, |mean|/mean|a|) with training holds that did lift; this tells me whether damping the velocity/acceleration input pathway could restore a net lift.

```python
O=otg[6]; A=A_tg[6]
print('target ep6 steps 108-124: actions j1..j7, grip | joint_vel j2,j4')
for t in range(108,124):
    print(t, A[t].round(2), '| vel', O[t,[32,34]].round(3), '| eef z', O[t,47].round(3))
def chatter_stats(A, t0, t1):
    a=A[t0:t1,:7]; ac=np.mean([np.corrcoef(a[:-1,j],a[1:,j])[0,1] for j in range(7)])
    return dict(lag1corr=round(ac,2), mean=a.mean(0).round(2), ratio=np.round(np.abs(a.mean(0))/np.abs(a).mean(0),2))
print('tg ep6 108-200', chatter_stats(A_tg[6],108,200))
print('tg ep6 200-400', chatter_stats(A_tg[6],200,400))
print('tr ep6 100-130 (lifting)', chatter_stats(A_tr[6],100,130))
print('tr ep0 150-400 (holding)', chatter_stats(A_tr[0],150,400))
print('tr ep0 20-70 (approach)', chatter_stats(A_tr[0],20,70))
print('tg ep16 wedge 150-400', chatter_stats(A_tg[16],150,400))
```