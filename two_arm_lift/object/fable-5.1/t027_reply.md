HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The surrogate tracks some episodes within ~1 cm (eps 3, 9) but diverges early in others (ep 0: 4 cm by t=10), so some observation channel is reconstructed poorly and the policy amplifies it. I will do a one-step teacher-forced comparison: from each recorded observation apply my dynamics and compare the predicted next observation with the recorded one channel by channel (in normalised units), and look at the resulting one-step action error. The channels with the largest normalised errors tell me what to fix (likely finger joints or the acceleration); a one-step action error well below 0.1 after the fix would make the surrogate trustworthy.

```python
def one_step(o, a):
    static=o[:13]
    q=np.array([o[F['robot0_joint_pos']], o[F['robot1_joint_pos']]]); v=np.array([o[F['robot0_joint_vel']], o[F['robot1_joint_vel']]])
    fq=np.array([o[F['robot0_gripper_qpos']][0], o[F['robot1_gripper_qpos']][0]])
    qn=q.copy(); vn=v.copy()
    for r in (0,1):
        ar = a[:7] if r==0 else a[8:15]
        for j in range(7): qn[r,j], vn[r,j] = step_joint(q[r,j], v[r,j], ar[j])
    ag=np.array([a[7],a[15]]); fqn=np.clip(fq + 0.094*((0.0277-0.0202*ag)-fq),0,0.04)
    return make_obs(static,qn,vn,v,fqn,fq)
E=[]; dA=[]
for e in range(0,100,3):
    for t in range(0,40):
        on = one_step(O_tr[e,t].astype(np.float64), A_tr[e,t]); E.append((on-O_tr[e,t+1])/std); dA.append(np.abs(act(on[None])[0]-A_tr[e,t+1]).mean())
E=np.array(E); dA=np.array(dA)
rms=np.sqrt((E**2).mean(0)); order=np.argsort(-rms)[:25]
print('one-step mean |Δaction|', dA.mean())
for i in order: print(f'{i:3d} {names[i]:26s} rms normalised err {rms[i]:.3f}  mean signed {E[:,i].mean():+.3f}')
```