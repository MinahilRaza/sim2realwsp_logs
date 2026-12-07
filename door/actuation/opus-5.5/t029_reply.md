HYPOTHESIS: The target environment applies actions 2 control steps late with a softer joint servo (kp≈25 vs 50). The latency makes the policy's velocity/acceleration feedback lightly damped. The resulting oscillation, together with the halved servo stiffness, lets the arm drift during the turn, possibly along kinematically redundant directions, until the policy stops pushing at the latch.

F1 is implemented exactly. The edited network equals the original evaluated with velocities and accelerations halved (max difference 1e-15), it is unchanged at zero velocity, and clipping of these inputs is negligible (≤0.03%). Action changes are moderate (0.02–0.3) and concentrated in the dynamic phases; after the door opens they are ≈0.01. Before deciding whether static torque compensation (output gain) is also needed, I want to know what kind of drift the failures show. A drift the eef "feels" (task-space offset under contact load) argues for stiffness/torque compensation. A drift in the arm's redundant null space, invisible to eef forces, would point to the dynamics (oscillation and saturation) rather than a static torque deficit. I'll compute the posture difference between target failures and target successes (and between targets and their training twins) at handle 0.6/0.85/1.0. I'll project it through the kinematic Jacobian to see what fraction moves the eef, and I'll compute the joint-space difference along the arm's null space.

```python
Jt=KJ['turn']['eef_pos'][0]  # 3x7
# include orientation: use quaternion Jacobian as extra rows (scaled)
Jfull=np.vstack([Jt, KJ['turn']['eef_quat_site'][0]*0.1])
U_,S_,Vt_=np.linalg.svd(Jt); null_pos=Vt_[3:].T  # 7x4 nullspace of position Jacobian
def posture_at(D,e,thr):
    t=at_hq(D,e,thr); return None if t is None else D['obs'][e,t,14:21]
for thr in [0.6,0.85,1.0]:
    for lbl,A_,B_ in [('tg fail - tg succ',[posture_at(tg,e,thr) for e in fails],[posture_at(tg,e,thr) for e in succ]),
                      ('tg fail - tr twin',[posture_at(tg,e,thr) for e in fails],[posture_at(tr,e,thr) for e in fails if posture_at(tr,e,thr) is not None]),
                      ('tg succ - tr twin',[posture_at(tg,e,thr) for e in succ],[posture_at(tr,e,thr) for e in succ])]:
        A_=np.array([a for a in A_ if a is not None]); B_=np.array([b for b in B_ if b is not None])
        dq=A_.mean(0)-B_.mean(0)
        eef=Jt@dq; nproj=null_pos.T@dq
        print(thr,lbl,'dq',dq.round(3),'|dq|',np.linalg.norm(dq).round(3),' eef disp (m)',eef.round(4),' frac in pos-nullspace',(np.linalg.norm(nproj)**2/np.linalg.norm(dq)**2).round(2))
# direct check: actual eef-handle offsets at those points
for thr in [0.85,1.0]:
    for lbl,D,eps in [('tg fail',tg,fails),('tg succ',tg,succ),('tr fail-twins',tr,[2,4,5,12,13,14,15]),('tr succ-twins',tr,succ)]:
        H=np.array([D['obs'][e,at_hq(D,e,thr),10:13] for e in eps if at_hq(D,e,thr) is not None]); E=np.array([D['obs'][e,at_hq(D,e,thr),49:52] for e in eps if at_hq(D,e,thr) is not None])
        print(thr,lbl,'h2e',H.mean(0).round(4),' eef',E.mean(0).round(3))
```