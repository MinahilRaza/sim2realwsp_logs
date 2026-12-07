HYPOTHESIS: before contact the only input difference between environments is the +3.5 mm shift in cube_pos z and gripper_to_cube z, because the cube is larger. That makes the policy close the gripper too early at a larger fraction of descents (25% vs 4%). After contact the finger-width reading is additionally shifted by +8 mm and the cube slips and sags, which depresses the hold-phase lift.

The descent table shows it: at 2.5-3.5 cm above the cube centre, P(a_grip > 0) is about 0.2 in the target and only 0.03-0.07 in training. Correcting the two cube-z readings by -3.6 mm removes some positive gripper commands in the 9 steps before closing (for example ep 1: 3 to 2, ep 9: 3 to 1). For the hold phase I'll look at what the policy commands in the sag window (t_rel 20-60), and test whether correcting the cube z reading, the width reading, or both moves the commanded vertical motion in the direction that counters the sag. I'll run the same shift in reverse on the training states, as a causal check of the direction.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def hold_window_obs(o, eps, lo=20, hi=60):
    rows=[]
    for e in eps:
        w = o[e,:,56]-o[e,:,57]
        tc = 40+np.argmax(w[40:]<0.07)
        if w[tc]>=0.07 or tc+hi>=500: continue
        rows.append(o[e,tc+lo:tc+hi])
    return np.concatenate(rows)
def cmd_xyz(Wt, O):
    act = policy_act(Wt, O)
    Js = np.array([jac(q) for q in O[:,10:17]])
    c = np.einsum('nij,nj->ni', Js, 0.05*act[:,:7])*1000
    return c.mean(0), act[:,7].mean(), act[:,:7].mean(0)
Otg = hold_window_obs(o_tg, good_tg); Otr = hold_window_obs(o_tr, good_tr)
k=1.2
def mod_open(O, k):  # pivot at open
    O2=O.copy(); O2[:,56]=0.04-k*(0.04-O[:,56]); O2[:,57]=-0.04-k*(-0.04-O[:,57]); return O2
def mod_z(O, d, both=True):
    O2=O.copy(); O2[:,2]+=d; 
    if both: O2[:,9]+=d
    return O2
print('mean commanded eef displacement (mm/step) x,y,z | mean a_grip')
print('TRAIN orig                     ', *[np.round(v,3) if not isinstance(v,np.ndarray) else v for v in cmd_xyz(W,Otr)[:2]])
print('TARGET orig                    ', *cmd_xyz(W,Otg)[:2])
print('TARGET cz,g2c -3.6mm           ', *cmd_xyz(W,mod_z(Otg,-0.0036))[:2])
print('TARGET cz only -3.6mm          ', *cmd_xyz(W,mod_z(Otg,-0.0036,False))[:2])
print('TARGET width map k=1.2         ', *cmd_xyz(W,mod_open(Otg,1.2))[:2])
print('TARGET both (cz,g2c + width)   ', *cmd_xyz(W,mod_open(mod_z(Otg,-0.0036),1.2))[:2])
print('TRAIN with +3.6mm cz,g2c       ', *cmd_xyz(W,mod_z(Otr,+0.0036))[:2])
print('TRAIN with width k=1/1.2 (wider)', *cmd_xyz(W,mod_open(Otr,1/1.2))[:2])
print('TRAIN both (target-like)       ', *cmd_xyz(W,mod_open(mod_z(Otr,+0.0036),1/1.2))[:2])
```