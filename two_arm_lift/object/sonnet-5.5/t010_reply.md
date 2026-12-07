HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's approach does not adapt to the handle height, which never varied in training. It descends along its trained path, the open fingers land on top of the raised handle loop (first finger contact at eef z ≈ 0.977, gripper 2 cm above the bar centre and 2-6 cm inboard), and the weak impedance controller cannot push off.

Finger contact begins in most failing episodes at eef z ≈ 0.976-0.980 with g2h z ≈ -0.02, which means resting on the bar or loop. Good grasps (e.g. seeds 13, 19, robot1 in several episodes) touch at z ≈ 0.94-0.95 with g2h z ≈ +0.01-0.02. Across the first 15 steps the policy's commanded displacement differs between target and training by only about 1 mm, although the handles are 2.8 cm higher. So the network barely responds to handle height.

To localise this, I'll measure with counterfactual forward passes how the commanded Cartesian displacement responds to each input group:
- shifting handle z / g2h z by the target amounts,
- shifting pot z,
- shifting the robot's own perceived height (eef z plus a joint offset that moves the gripper by 2.8 cm).

I'll do this on recorded approach states (training steps 5-30). If cmd z barely responds to g2h/handle z but strongly to the robot's proprioceptive height, the descent is anchored to absolute configuration. A "virtual height recalibration" of proprioceptive inputs would then be the principled fix.

```python
W = {k: load_original(k) for k in NAMES}
def cmd_from_obs(obs, Wd=None):
    Wd = Wd or W
    a = policy_act(Wd, obs)
    return a
def cart_cmd(obs, a, r):
    return cmd_disp(obs, a, r)
# Jacobian helper (numerical FK jacobian, position + orientation via z/x axes)
def fk_full(q,P):
    yaw,tx,ty,tz,off=P
    T=fk_flange(q); Rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    pos=(T[...,:3,3]+T[...,:3,2]*off)@Rz.T+np.array([tx,ty,tz]); R=Rz@T[...,:3,:3]
    return pos,R
def jac(q,P,h=1e-6):
    p0,R0=fk_full(q,P); J=np.zeros((6,7))
    for j in range(7):
        dq=np.zeros(7); dq[j]=h; p1,R1=fk_full(q+dq,P)
        dR=R1@R0.T; w=np.array([dR[2,1]-dR[1,2],dR[0,2]-dR[2,0],dR[1,0]-dR[0,1]])/2
        J[:3,j]=(p1-p0)/h; J[3:,j]=w/h
    return J
# approach states from training: steps 5-30 all episodes
S = O_tr[:,5:30].reshape(-1,119)
a_base = policy_act(W, S)
def resp(obs_mod, label):
    a_mod = policy_act(W, obs_mod)
    for r in (0,1):
        d = cmd_disp(obs_mod, a_mod, r) - cmd_disp(S, a_base, r)
        print(label, 'robot',r,'mean dcmd',d.mean(0).round(4), 'grip a change', (a_mod[:,7+8*r]-a_base[:,7+8*r]).mean().round(3))
m=S.copy(); m[:,[9,12]]+=0.028; m[:,[15,18]]+=0.028; resp(m,'handle z+g2h z +2.8cm')
m=S.copy(); m[:,[15,18]]+=0.028; resp(m,'g2h z only +2.8cm')
m=S.copy(); m[:,[9,12]]+=0.028; resp(m,'handle z only +2.8cm')
m=S.copy(); m[:,2]+=0.014; resp(m,'pot z +1.4cm')
```