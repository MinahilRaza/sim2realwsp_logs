HYPOTHESIS: robot0's joint damping is halved in the target environment (damping ratio 1 → 0.5), which makes robot0's motions under the policy faster and less damped, leading to pot disturbance and missed or lost grasps. Robot1 is unchanged.

The orientation observations are the FK flange rotation times a constant offset: a ±45° rotation about z, with a spread of only 1e-4 across samples. So the full robot0 end-effector observation can be recomputed from joint angles. The joint_acc observation is only partly explained by the free-space controller model (R² 0.88–0.96 on j0, much lower on other joints, because qacc also contains coupling and contact terms). For the linearisation I will therefore model it as kp·(goal − q) − kd·v, and first check how much the policy actually relies on joint_acc. Now I will build the observation-recompute function for robot0. Then I will compute, by finite differences of forward passes at recorded states, the policy's pre-clip Jacobians of robot0's arm outputs with respect to q (through joint, trig, eef pose and gripper-to-handle fields), v and acc. I will verify the recompute on recorded states: recomputing the observation from the recorded q must reproduce the recorded observation, which validates the model.

```python
def quat_from_R(R): return Rot.from_matrix(R).as_quat()   # x,y,z,w
OFF_Q = {0: offs_q0 if False else None}
# store offsets from previous run (recompute quickly)
def get_offsets(r):
    qs,qf,qsf,yaw = [(slice(19,26),slice(57,61),slice(61,65),np.pi/2),(slice(69,76),slice(107,111),slice(111,115),-np.pi/2)][r]
    A_=[];B_=[]
    for o_ in samp:
        Rf = R_world_flange(o_[qs].astype(float), yaw)
        A_.append(Rf.T @ Rot.from_quat(o_[qf]).as_matrix()); B_.append(Rf.T @ Rot.from_quat(o_[qsf]).as_matrix())
    U,_,Vt = np.linalg.svd(np.mean(A_,0)); RA = U@Vt; U,_,Vt = np.linalg.svd(np.mean(B_,0)); RB = U@Vt
    return RA, RB
RA0, RB0 = get_offsets(0)
BASE0 = np.array([0,-0.56,0.912]); YAW0 = np.pi/2; DT0 = 0.0965
def recompute_robot0(o_, q, v, acc=None):
    o2 = o_.copy()
    o2[19:26] = q; o2[26:33] = np.cos(q); o2[33:40] = np.sin(q); o2[40:47] = v
    if acc is not None: o2[47:54] = acc
    Tm = fk_flange(q); Rw = rotz(YAW0) @ Tm[:3,:3]
    p = BASE0 + rotz(YAW0) @ (Tm[:3,3] + Tm[:3,2]*DT0)
    o2[54:57] = p
    qa = quat_from_R(Rw @ RA0); qa = qa if np.dot(qa, o_[57:61]) >= 0 else -qa
    qb = quat_from_R(Rw @ RB0); qb = qb if np.dot(qb, o_[61:65]) >= 0 else -qb
    o2[57:61] = qa; o2[61:65] = qb
    o2[13:16] = o_[7:10] - p
    return o2
# validate
errs=[]
for o_ in tg['obs'][3, ::20]:
    o2 = recompute_robot0(o_.astype(float), o_[19:26].astype(float), o_[40:47].astype(float))
    errs.append(np.abs(o2-o_).max())
print('recompute max abs err over samples: %.2e' % max(errs))
for k in ['robot0_eef_pos','robot0_eef_quat','robot0_eef_quat_site','gripper0_to_handle0']:
    pass
# policy reliance on joint_acc: change acc obs by its typical step-to-step variation
o = tg['obs'].reshape(-1,119)[::5]
dacc = np.std(np.diff(tg['obs'][:,:,47:54],axis=1)); print('typical |acc| std %.3f, norm std of acc inputs' % np.abs(tg['obs'][:,:,47:54]).std(), np.round(sig[47:54],3))
o2 = o.copy(); o2[:,47:54] += np.random.default_rng(0).normal(0, 1.0, (len(o),7))*np.abs(tg['obs'][:,:,47:54]).std()
print('mean |dA robot0 arm| when perturbing acc by 1 std: %.4f' % np.abs(act(W,o2)-act(W,o))[:,0:7].mean())
o3 = o.copy(); o3[:,40:47] += np.random.default_rng(0).normal(0, 1.0, (len(o),7))*np.abs(tg['obs'][:,:,40:47]).std()
print('mean |dA robot0 arm| when perturbing vel by 1 std: %.4f' % np.abs(act(W,o3)-act(W,o))[:,0:7].mean())
```