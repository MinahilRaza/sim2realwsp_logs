HYPOTHESIS: The network times the lift on robot0's finger *velocity* (it lifts when the fingers stop moving, i.e. when they have closed on the handle); in the target robot0's fingers close at ~0.55× speed, so their slow closing velocity (~−0.04 m/s instead of −0.07) is already read as "fingers stopped" and the lift starts before contact.

The replacement test shows robot0_gripper_qvel is the single most important lift trigger (replacing it with its pre-lift value cuts the lift command by 0.80 of 2.24 for robot0 and 0.46 of 1.13 for robot1), followed by joint velocities; finger position itself matters little (−0.21). This supports a velocity-based "fingers have stopped" cue, which the slower gripper fools. I now scan the lift command as a function of robot0's finger velocity at lift onset (training) to see the threshold, and compare robot0's finger closing velocities in training vs target. If the lift command drops strongly between qvel −0.04 and −0.07, the natural causal fix is to rescale the robot0_gripper_qvel input columns of W0 by ≈1/0.55 so the network reads the slow gripper's velocity as it would in training.

```python
vals=[0.0,-0.01,-0.02,-0.03,-0.04,-0.05,-0.06,-0.07,-0.09,-0.12]
print('lift proj (r0, r1) and a0grip at lift onset vs robot0 finger qvel (train onsets, mean over eps)')
for v in vals:
    O2=O_l.copy(); O2[:,F['robot0_gripper_qvel']]=[v,-v]
    a=act(W,O2); lp=lift_proj(a)
    print(f'qvel {v:6.2f}  r0 {lp[:,0].mean():6.2f}  r1 {lp[:,1].mean():6.2f}   a0grip {a[:,7].mean():5.2f}  a1grip {a[:,15].mean():5.2f}  joint1 r0 {a[:,1].mean():5.2f} r1 {a[:,9].mean():5.2f}')
# finger closing velocity statistics: during closing (q between 0.035 and 0.02 and decreasing)
def closing_vel(obs, acts, T):
    vs=[]
    for e in range(obs.shape[0]):
        c=int(T.close0[e]); 
        if c<0: continue
        q=fld(obs[e],'robot0_gripper_qpos')[:,0]; qv=fld(obs[e],'robot0_gripper_qvel')[:,0]
        for t in range(c, c+20):
            if 0.02<q[t]<0.035 and q[t+1]<q[t]: vs.append(qv[t])
    return np.array(vs)
v_tr=closing_vel(tr['obs'],tr['actions'],T_tr); v_tg=closing_vel(tg['obs'],tg['actions'],T_tg)
print('robot0 closing qvel train: mean %.4f median %.4f ; target: mean %.4f median %.4f ; ratio %.2f'%(v_tr.mean(),np.median(v_tr),v_tg.mean(),np.median(v_tg),v_tg.mean()/v_tr.mean()))
def closing_vel1(obs, acts, T):
    vs=[]
    for e in range(obs.shape[0]):
        c=int(T.close1[e]); 
        if c<0: continue
        q=fld(obs[e],'robot1_gripper_qpos')[:,0]; qv=fld(obs[e],'robot1_gripper_qvel')[:,0]
        for t in range(c, c+20):
            if 0.02<q[t]<0.035 and q[t+1]<q[t]: vs.append(qv[t])
    return np.array(vs)
v1_tr=closing_vel1(tr['obs'],tr['actions'],T_tr); v1_tg=closing_vel1(tg['obs'],tg['actions'],T_tg)
print('robot1 closing qvel train: mean %.4f ; target: mean %.4f'%(v1_tr.mean(), v1_tg.mean()))
print('norm mean/std of gripper qvel cols:', mu[F['robot0_gripper_qvel']], np.sqrt(var[F['robot0_gripper_qvel']]), mu[F['robot1_gripper_qvel']], np.sqrt(var[F['robot1_gripper_qvel']]))
print('norm mean/std of gripper qpos cols:', mu[F['robot0_gripper_qpos']], np.sqrt(var[F['robot0_gripper_qpos']]))
```