HYPOTHESIS: The target delays every action by 3 steps (150 ms) and the arm controller is softer (kp about halved, cruise speed ×0.72), so the policy's high-gain joint feedback enters a limit cycle that ruins alignment and gripper timing.

The joint_acc fit agrees with a halved stiffness: the action coefficient goes from 2.8 to 1.33 (×0.47) and the velocity coefficient from −19 to −12 (×0.65 ≈ √0.5). The kinematic maps are clean (R² mostly ≥ 0.99), so "state a little later" is a linear function of joint_vel in observation space. Now I will compute the policy's effective gains Kq and Kv at recorded training approach states and the spectral radius of the identified linear loop for training and target. I will use unsaturated raw outputs and a 7-joint MIMO model, masking joints that are saturated. I expect ρ well above 1 in the target.

```python
dt=0.05
def out_raw(W,obs): return policy_forward(W,obs)[5]
obs_t=np.arange
mod_tr=dict(a=0.4348,b=0.0876,k=0,c=(0.021,0.0295)); mod_tg=dict(a=0.565,b=0.048,k=3,c=(0.0218,0.0285))
J_mid,_=jac(tg,range(20),40,130,[45,46,47,48,49,50,51,52,53,54,55])
def obs_dq(o,J=J_mid):
    """matrix 60x7: d obs / d q at obs o"""
    M=np.zeros((60,7)); M[10:17]=np.eye(7); q=o[10:17]
    M[17:24]=np.diag(-np.sin(q)); M[24:31]=np.diag(np.cos(q)); M[45:56]=J; M[7:10]=-J[:3]; return M
def gains(W,o,f=1e-3):
    M=obs_dq(o); Kq=np.zeros((8,7));Kv=np.zeros((8,7));Ka=np.zeros((8,7))
    for j in range(7):
        d=M[:,j]; Kq[:,j]=(out_raw(W,(o+f*d)[None])[0]-out_raw(W,(o-f*d)[None])[0])/(2*f)
        dv=np.zeros(60);dv[31+j]=1; Kv[:,j]=(out_raw(W,(o+f*dv)[None])[0]-out_raw(W,(o-f*dv)[None])[0])/(2*f)
        da=np.zeros(60);da[38+j]=1; Ka[:,j]=(out_raw(W,(o+f*da)[None])[0]-out_raw(W,(o-f*da)[None])[0])/(2*f)
    return Kq,Kv,Ka
def loop(Kq,Kv,Ka,mod,act):
    # state: q(7), v(7), u_{t-1..t-k-1} ; acc(t)= ca*v + cu*u(t-k-1)
    k=mod['k']; a,b=mod['a'],mod['b']; c0,c1=mod['c']; ca,cu=(-18.5,2.75) if k==0 else (-12.4,1.32)
    n=14+7*(k+1); A=np.zeros((n,n)); D=np.diag(act.astype(float)); I=np.eye(7)
    # u(t)=Kq q + Kv v + Ka (ca v + cu u_{t-k-1})
    U=np.zeros((7,n)); U[:,:7]=Kq; U[:,7:14]=Kv+ca*Ka; U[:,14+7*k:14+7*(k+1)]+=cu*Ka; U=D@U
    Ud=np.zeros((7,n))
    if k==0: Ud=U
    else: Ud[:,14+7*(k-1):14+7*k]=I   # u(t-k)
    Vn=np.zeros((7,n)); Vn[:,7:14]=a*I; Vn+=b*Ud
    A[7:14]=Vn; A[:7,:7]=I; A[:7,7:14]+=c0*I; A[:7]+=c1*Vn
    A[14:21]=U
    for i in range(1,k+1): A[14+7*i:21+7*i,14+7*(i-1):14+7*i]=I
    ev=np.linalg.eigvals(A); i=np.argmax(np.abs(ev)); return np.abs(ev[i]), (2*np.pi/abs(np.angle(ev[i])) if abs(np.angle(ev[i]))>1e-3 else np.inf)
def study(W,D,E,ts,label,scale=1.0):
    rs=[];KQ=[];KV=[];KA=[]
    for e in E:
        for t in ts:
            o=D['obs'][e,t].astype(float); u=out_raw(W,o[None])[0,:7]; act=np.abs(u)<1.0
            K=gains(W,o); KQ.append(np.diag(K[0][:7]));KV.append(np.diag(K[1][:7]));KA.append(np.diag(K[2][:7]))
            rs.append(loop(*[scale*k[:7] for k in K],mod_tr,act)+loop(*[scale*k[:7] for k in K],mod_tg,act)+(act.sum(),))
    rs=np.array(rs); print(label,'rho train med/90%',np.median(rs[:,0]),np.percentile(rs[:,0],90),'period',np.median(rs[:,1]),'| rho target',np.median(rs[:,2]),np.percentile(rs[:,2],90),'period',np.median(rs[:,3]),'active joints',rs[:,4].mean())
    print('  diag Kq',np.median(KQ,0),'\n  diag Kv',np.median(KV,0),'\n  diag Ka',np.median(KA,0))
W=current_weights()
study(W,tr,range(0,100,5),[20,30,40],'train t20-40'); study(W,tr,range(0,100,5),[50,60,70],'train t50-70'); study(W,tr,range(0,100,5),[110,160,220],'train held'); study(W,tg,range(20),[30,60,90],'target t30-90')
```