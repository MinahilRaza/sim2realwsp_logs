HYPOTHESIS: The target carton is about 3.7 cm shorter, with the same cross-section and its top near 0.925 m instead of 0.962 m. The policy closes the gripper at roughly the same absolute hand height as in training (≈0.93-0.94 m), so the fingers land on the thin gable top or above the carton, and the grasp fails, slips or needs slow retries.

The height map confirms the carton is shorter, not just shifted. In training, pad-contact grasps hold up to 6-7 cm above the carton centre (85% at 6-7 cm, 58% at 7-8 cm). In the target the success rate drops much earlier: 86% at 3-4 cm, 56% at 4-5 cm, 24% at 5-6 cm, 0% above 6 cm. The body-to-top transition is therefore about 2.3 cm closer to the centre, which with a centre 1.84 cm lower puts the top roughly 3.7-4 cm lower in absolute terms. Before touching the network I need a readout of the intended hand motion, so I'll build Panda forward kinematics from remembered DH parameters. The base offset and tool offset will be estimated from the logged joint_pos→eef_pos pairs, and the remembered values checked against the data. If FK reproduces eef_pos to about a millimetre, I can map any 7-joint action to a commanded Cartesian displacement and test counterfactually which inputs set the descent height.

```python
def dh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a],[st*ca, ct*ca, -sa, -d*sa],[st*sa, ct*sa, ca, d*ca],[0,0,0,1]])
A = [0,0,0,0.0825,-0.0825,0,0.088]; D=[0.333,0,0.316,0,0.384,0,0]; AL=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def fk_flange(q):
    T=np.eye(4)
    for i in range(7): T=T@dh(A[i],D[i],AL[i],q[i])
    T=T@dh(0,0.107,0,0)
    return T
# check orientation vs eef_quat and fit base offset + tool offset (z along flange) by linear least squares (model of data)
o = tr['obs'][:5].reshape(-1,64)[::7]
P=[];Y=[];Rs=[]
for row in o:
    T=fk_flange(row[14:21]); Rs.append(T[:3,:3])
    # eef = base + p_fl + R_fl @ [0,0,t]  (unknowns: base xyz, t)
    P.append(np.c_[np.eye(3), T[:3,2:3]]); Y.append(row[49:52]-T[:3,3])
P=np.vstack(P); Y=np.concatenate(Y)
sol,res,_,_=np.linalg.lstsq(P,Y,rcond=None); print('base',sol[:3],'tool',sol[3])
err = (P@sol-Y).reshape(-1,3); print('pos err max', np.abs(err).max(), 'rms', np.sqrt((err**2).mean()))
# orientation check
Re = Rot.from_quat(o[:,52:56]).as_matrix()
ang = [np.degrees(Rot.from_matrix(Rs[i].T@Re[i]).magnitude()) for i in range(len(o))]
print('orientation diff deg (flange vs eef_quat): mean', np.mean(ang), 'std', np.std(ang))
print(Rot.from_matrix(Rs[0].T@Re[0]).as_euler('xyz',degrees=True))
```