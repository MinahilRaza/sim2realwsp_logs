HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× (and acceleration ≈0.53×) of training for the same commands because of a 2-step dead time and half stiffness, so the cue fires too early and the coordination breaks.

The velocity-scaling edit shifts the gripper command toward "open" at heights above 7 cm on target states (e.g. +0.23 → −0.10 at 7–9 cm with ×1.6) while keeping it near neutral/closing at 5.5–7 cm, but on recorded states alone I cannot tell whether the edited policy would still close at grasp height in the target, because the recorded low-height states come from already-failing approaches. To compare candidate edits in closed loop I will build a surrogate model of the free-space approach phase from the data: the fitted linear joint-velocity plant for each environment, forward kinematics for the grip site (Panda DH parameters from memory, with the tool offset and base position fitted to the recorded eef_pos and verified), a finger model, and the derived observation fields. First step: verify the Panda FK reproduces the recorded eef_pos to a few mm and check how joint positions integrate velocities.

```python
# check q integration: q[t+1]-q[t] vs v[t+1]*dt
dq = jp_tr[0,1:]-jp_tr[0,:-1]; print('corr dq vs v[t+1]*0.05', np.round([np.corrcoef(dq[:,j], jv_tr[0,1:,j]*0.05)[0,1] for j in range(7)],3), 'ratio', np.round((dq*jv_tr[0,1:]).sum(0)/((jv_tr[0,1:]*0.05)**2).sum(0),3))
print('ratio vs v[t]', np.round((dq*jv_tr[0,:-1]).sum(0)/((jv_tr[0,:-1]*0.05)**2).sum(0),3), 'vs avg', np.round((dq*(jv_tr[0,:-1]+jv_tr[0,1:])/2).sum(0)/(((jv_tr[0,:-1]+jv_tr[0,1:])/2*0.05)**2).sum(0),3))
# Panda FK (modified DH, remembered values -- to be verified against data)
DH = [(0,0.333,0),(0,0,-np.pi/2),(0,0.316,np.pi/2),(0.0825,0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0,0,np.pi/2),(0.088,0,np.pi/2)]
def tf(a,d,alpha,theta):
    ca,sa,ct,st=np.cos(alpha),np.sin(alpha),np.cos(theta),np.sin(theta)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1]])
def fk_flange(q):
    T=np.eye(4)
    for (a,d,al),th in zip(DH,q): T=T@tf(a,d,al,th)
    T=T@tf(0,0.107,0,0)  # flange
    return T
Q = tr['obs'][:, :, 14:21].reshape(-1,7); P = tr['obs'][:, :, 49:52].reshape(-1,3)
sel = np.random.default_rng(1).choice(len(Q), 4000, replace=False)
Ts = np.array([fk_flange(q) for q in Q[sel]])
# eef = base + R_flange @ off + p_flange  -> linear in (base, off): solve least squares
A = np.zeros((len(sel)*3, 6)); y = np.zeros(len(sel)*3)
for i,T in enumerate(Ts):
    A[3*i:3*i+3, :3] = np.eye(3); A[3*i:3*i+3, 3:] = T[:3,:3]; y[3*i:3*i+3] = P[sel][i]-T[:3,3]
sol,_,_,_ = lstsq(A,y,rcond=None); print('base pos', np.round(sol[:3],4), 'tool offset in flange frame', np.round(sol[3:],4))
pred = np.array([T[:3,3]+sol[:3]+T[:3,:3]@sol[3:] for T in Ts]); res = pred-P[sel]
print('FK residual: rms (m)', np.round(np.sqrt((res**2).mean(0)),5), 'max', np.round(np.abs(res).max(0),4))
```