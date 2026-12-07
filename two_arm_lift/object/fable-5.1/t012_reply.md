HYPOTHESIS: the target pot body is scaled ~1.2 (rim and handles 2.8 cm higher, walls 1.4 cm further out); the policy's approach path, tuned to the small pot, brings the inner finger onto/against the raised rim while the gripper is still ~4 cm inside the bar, and the arm stays contact-blocked there.

Both FKs are now validated (robot1 base at (0, 0.56, 0.912), yaw −π/2, 0.05 mm error; note the robot1 observation slices start at 69 for joint_pos, 90 for joint_vel, 104 for eef_pos, 115 for gripper_qpos — I will use OBS_FIELDS from now on). I will compute numerical Jacobians and translate the commanded joint deltas (0.05·a) into the intended Cartesian gripper displacement in the handle frame (inward/along/up) for the stuck phase of the failing target episodes and for the training approach. If the stuck policy mainly commands downward motion (into the rim) with little outward component, that explains why it stays blocked and tells me which output direction to strengthen (outward/upward); if it commands outward motion but the arm does not move, a different blocking mechanism is at work.

```python
F = OBS_FIELDS
BASE = {0:((0,-0.56,0.912), np.pi/2), 1:((0,0.56,0.912), -np.pi/2)}
def eef_of(q, robot): pos,yaw = BASE[robot]; return eef_pos(q,pos,yaw,0.0965)
def jac(q, robot, h=1e-5):
    J = np.zeros((3,7)); e0 = eef_of(q,robot)
    for j in range(7):
        qq=q.copy(); qq[j]+=h; J[:,j]=(eef_of(qq,robot)-e0)/h
    return J
def handle_frame(o, robot):
    hs = F['handle0_xpos'] if robot==0 else F['handle1_xpos']
    h=o[hs]; p=o[0:3]; u=p[:2]-h[:2]; u=u/np.linalg.norm(u); v=np.array([-u[1],u[0]])
    R = np.array([[u[0],u[1],0],[v[0],v[1],0],[0,0,1]]); return R  # rows: inward, along, up
def intended_motion(o, a, robot):
    qs = F['robot0_joint_pos'] if robot==0 else F['robot1_joint_pos']
    q=o[qs]; J=jac(q,robot); dq=0.05*(a[:7] if robot==0 else a[8:15])
    return handle_frame(o,robot)@(J@dq)
k=0; s=seeds_tg[k]
print('seed 0 robot0: intended eef motion per step (inward, along, up) [m], and eef rel handle')
for t in [0,8,16,24,32,40,60,100,200,300,400]:
    print(f't={t:3d} TARGET intend {np.round(intended_motion(O_tg[k,t],A_tg[k,t],0)*1000,1)} mm  rel {np.round(rel_in_handle_frame(O_tg[k,t],0)*1000,0)} | TRAIN intend {np.round(intended_motion(O_tr[s,t],A_tr[s,t],0)*1000,1)} rel {np.round(rel_in_handle_frame(O_tr[s,t],0)*1000,0)}')
# actual achieved eef motion per step in target stuck phase
print('achieved eef motion target t=100..101', np.round((O_tg[k,101,F['robot0_eef_pos']]-O_tg[k,100,F['robot0_eef_pos']])*1000,2))
```