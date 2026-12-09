HYPOTHESIS: In the target environment the policy goes into a ~4–5 Hz limit cycle near the goal. The cycle is dominated by the wrist-roll (wr1) action, whose action std is 5× training's; the other joints carry ~4.2 Hz components. Its trigger is either the slower and staler real command path, or an observation channel that behaves differently on the robot (e.g. a wrist joint velocity or the gripper reading), which the policy then amplifies.

The FFT result is striking. After `near`, 65–76% of the action-oscillation power in the target rollouts is in wr1 at ~4.9–5.0 Hz; the other joints peak at ~4.2 Hz. The per-joint action std is 3–6× larger than in training (wr1: 0.10–0.16 vs 0.02–0.05). Before attributing this purely to delay, I must check whether the observations themselves differ between environments. Next I will compare observation statistics in the near-goal phase, field by field: base signals, joint positions and velocities, f1x, tip_vel. I will report the target mean and std next to training. A field with a constant offset or much larger noise in the target (e.g. wr1 velocity or the gripper angle) would be a candidate input-side cause. Similar stats except for oscillation-driven variance would point back to the actuation path.

```python
def near_obs(D, es):
    out=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05)); out.append(D['obs'][e,n0:L])
    return np.concatenate(out)
tr_es=[e for e in range(100) if tr['success'][e]]
To=near_obs(tg, range(20)); Tr=near_obs(tr, tr_es)
To_all=np.concatenate([tg['obs'][e,:int(tg['length'][e])] for e in range(20)]); Tr_all=np.concatenate([tr['obs'][e,:int(tr['length'][e])] for e in range(100)])
jn=['sh0','sh1','el0','el1','wr0','wr1','f1x']
def show(field, labels):
    sl=F[field]
    for i,lbl in enumerate(labels):
        j=sl.start+i
        print(f"{field:18s}{lbl:5s} near: TR mean {Tr[:,j].mean():+.4f} std {Tr[:,j].std():.4f} | TG mean {To[:,j].mean():+.4f} std {To[:,j].std():.4f} || all: TR {Tr_all[:,j].mean():+.4f}/{Tr_all[:,j].std():.4f} TG {To_all[:,j].mean():+.4f}/{To_all[:,j].std():.4f}")
show('base_lin_vel',['x','y','z']); show('base_ang_vel',['x','y','z']); show('projected_gravity',['x','y','z']); show('body_pose',['p','r','h'])
show('hist5_arm_q_rel',jn); show('hist5_arm_qd',jn); show('hist5_tip_vel',['x','y','z'])
```