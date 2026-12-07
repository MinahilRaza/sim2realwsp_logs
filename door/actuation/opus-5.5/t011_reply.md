HYPOTHESIS: The target environment delays the action vector by ~2 steps and roughly halves the joint servo stiffness (kp≈25), so the arm moves later, slower and with less force. In 9/20 episodes the handle stalls at ≈1.09 rad while the arm commands saturated actions, before the latch releases, and the gripper never closes on the handle.

In failed target episode 2, the handle rises at a slower rate than in training, then stalls at 1.091 rad from t≈240 with a2=a3=+1 saturated and a1≈0. The hinge is frozen at 0.044, and the finger width stays ≈0.07–0.08 (open), while the gripper command oscillates around zero. In training at the same handle angle (~1.09) the hinge was already accelerating and the fingers were closing during the pull. I need to separate a force limit (a weaker servo can't push the handle past the latch region) from a policy-decision problem (gripper not closing or wrong arm direction). I'll compare successful and failed target episodes at matched handle angles: hinge vs handle curves, finger width, gripper command, joint positions (to rule out joint limits) and joint velocities. If successes and failures differ mainly in gripper closure or arm posture before the stall, the problem is in the policy's behaviour, not raw force.

```python
lim_lo=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973]); lim_hi=-lim_lo; lim_hi[3]=-0.0698; lim_hi[5]=3.7525
def at_hq(D,e,thr):
    o=D['obs'][e]; idx=np.where(np.abs(o[:,13])>thr)[0]
    return idx[0] if len(idx) else None
rows=[]
for name,D,E in [('tr',tr,20),('tg',tg,20)]:
    for e in range(E):
        for thr in [0.8,1.0]:
            t=at_hq(D,e,thr)
            if t is None: continue
            o=D['obs'][e]; a=D['actions'][e]
            rows.append(dict(env=name,ep=e,succ=int(D['success'][e]),thr=thr,t=t,hinge=round(o[t,6],3),gw=round(o[t,60]-o[t,61],3),
                             g_cmd20=round(a[max(0,t-20):t,7].mean(),2), dist=round(np.linalg.norm(o[t,10:13]),3),
                             h2e=np.round(o[t,10:13],3).tolist(), q=np.round(o[t,14:21],2).tolist()))
df=pd.DataFrame(rows)
print(df[df.thr==1.0].to_string())
```