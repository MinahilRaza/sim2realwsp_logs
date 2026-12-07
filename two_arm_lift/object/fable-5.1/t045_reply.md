HYPOTHESIS: With the pot body 1.2× larger, the handle loops/rim sit 2.8 cm higher; the policy's descent during the reach is only partly driven by the gripper-to-handle vector and largely by absolute cues (pot/eef height, learned timing), so the fingers come down onto the handle loop ~4 cm inboard of the bar, the arm stalls there (eef frozen at ~2 cm above handle height), and the grasp never happens.

The time series show the mechanism clearly: in failing target episodes the eef descends to z≈0.975–0.978 while still 4–6 cm inboard of the handle bar and then stops moving entirely for the rest of the episode (seed 0 arm0, seed 3 both arms), whereas in training the eef at the same horizontal offset is at ≈0.966 and continues outward/down around the bar; the target handle plane is at 0.958, so the fingertips are resting on the loop. In the successful target episodes the eef happened to pass above the loop (seed 13: up −8 at out +1). To be able to judge edits offline I need the mapping from joint actions to intended end-effector motion; I now implement Panda forward kinematics (standard DH parameters as remembered values, base poses from the task description, grip-site offset checked against the data), verify it reproduces robot0/robot1 eef_pos in the data, and inspect the commanded motion in the stuck states (large commands blocked by contact vs. converged commands). Agreement of FK with recorded eef_pos to a few mm confirms the tool; stuck-state commands pointing down/outward would confirm a contact stall.

```python
import numpy as np
def dh(a,d,alpha,theta):
    ca,sa,ct,st=np.cos(alpha),np.sin(alpha),np.cos(theta),np.sin(theta)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1]])
DH=[(0,0.333,0),(0,0,-np.pi/2),(0,0.316,np.pi/2),(0.0825,0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0,0,np.pi/2),(0.088,0,np.pi/2)]
def fk(q, base_pos, base_yaw, tool_z):
    T=np.eye(4); T[:3,:3]=np.array([[np.cos(base_yaw),-np.sin(base_yaw),0],[np.sin(base_yaw),np.cos(base_yaw),0],[0,0,1]]); T[:3,3]=base_pos
    for (a,d,al),th in zip(DH,q): T=T@dh(a,d,al,th)
    T=T@dh(0,0.107+tool_z,0,0)
    return T[:3,3], T[:3,:3]
# fit base yaw and tool offset by scanning (kinematic model check)
o=o_tr; best=None
for yaw in [0,np.pi/2,np.pi,-np.pi/2]:
    for tz in np.arange(0.08,0.13,0.005):
        err=[]
        for e in range(0,100,10):
            for t in range(0,500,50):
                p,_=fk(o[e,t,19:26],np.array([0,-0.56,0.912]),yaw,tz); err.append(np.linalg.norm(p-o[e,t,54:57]))
        m=np.mean(err)
        if best is None or m<best[0]: best=(m,yaw,tz)
print('robot0 best (mean err m, yaw, tool z):',best)
best1=None
for yaw in [0,np.pi/2,np.pi,-np.pi/2]:
    for tz in np.arange(0.08,0.13,0.005):
        err=[]
        for e in range(0,100,10):
            for t in range(0,500,50):
                p,_=fk(o[e,t,69:76],np.array([0,0.56,0.912]),yaw,tz); err.append(np.linalg.norm(p-o[e,t,104:107]))
        m=np.mean(err)
        if best1 is None or m<best1[0]: best1=(m,yaw,tz)
print('robot1 best:',best1)
```