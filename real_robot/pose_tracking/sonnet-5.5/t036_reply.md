HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz.

Two quite different arm models give the same over-ringing on goals 0 and 1, so the arm model is probably not what is missing. The surrogate also simplifies the observation: it fixes the body at rest and holds the gripper still, whereas on the robot the gripper joint and the body rates shake along with the arm. I will rebuild observations from the recorded joint states with those simplifications and measure how much the policy's action ripple changes compared with the true recorded observations. A large change would show these signals matter, either as missing damping in my surrogate or as a second sensitivity of the policy.

```python
def build_obs_from_rec(i, zero_base=False, zero_grip=False):
    O = tg['obs'][i,:tg['length'][i]].astype(np.float64).copy()
    n=len(O)
    if zero_base:
        O[:,0:12]=NOM_BASE
    for h_ in range(6):
        o=12+23*h_
        q7=O[:,o:o+7]+DEF7; qd7=O[:,o+7:o+14].copy()
        if zero_grip:
            q7=q7.copy(); q7[:,6]=0; qd7[:,6]=0
        tip,tv=fk_batch(q7,qd7)
        O[:,o:o+7]=q7-DEF7; O[:,o+7:o+14]=qd7
        O[:,o+17:o+20]=5*(O[:,o+14:o+17]-tip); O[:,o+20:o+23]=tv   # tip velocity without base motion
    return O.astype(np.float32)
def check_tipv(i):
    O=tg['obs'][i,:tg['length'][i]].astype(float)
    q7=O[:,127:134]+DEF7; qd7=O[:,134:141]; tip,tv=fk_batch(q7,qd7)
    base_v=O[:,0:3]; base_w=O[:,3:6]
    pred=base_v+np.cross(base_w,tip)+tv
    return np.abs(pred-O[:,147:150]).max(), np.abs(tv-O[:,147:150]).mean(0), np.abs(O[:,147:150]).mean(0)
for i in [0,1,2]: print(i,'tipv recon max err',check_tipv(i)[0], 'base contribution mean', np.round(check_tipv(i)[1],3), 'tipv mean abs', np.round(check_tipv(i)[2],3))
for zb,zg in [(False,False),(True,False),(False,True),(True,True)]:
    rms=[];diff=[]
    for i in range(20):
        n=tg['length'][i]
        X=build_obs_from_rec(i,zb,zg); a=np.clip(fwd(W32(W0orig),X),-3,3)
        rms.append(((a-smooth(a))[100:-8]**2).mean(0)); diff.append(((a-tg['actions'][i,:n])[100:]**2).mean(0))
    print('zero_base',zb,'zero_grip',zg,'| action ripple rms', np.round(np.sqrt(np.mean(rms,0))[:6],3), '| rms diff to recorded', np.round(np.sqrt(np.mean(diff,0))[:6],3))
# which rollouts: goal0 late
for zb,zg in [(False,False),(True,False),(False,True),(True,True)]:
    X=build_obs_from_rec(0,zb,zg); a=np.clip(fwd(W32(W0orig),X),-3,3)
    print('g0', zb,zg, 'ripple', np.round(np.sqrt(((a-smooth(a))[300:-8]**2).mean(0))[:6],3), 'mean', np.round(a[300:].mean(0)[:6],3))
```