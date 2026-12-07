HYPOTHESIS: the target has more resistance in the door system (handle spring, handle or hinge friction or damping), which loads the grasp (finger 0 gets pushed out to its limit), slows handle turning and door opening, and sometimes stalls the hand against the handle.

Several findings point to extra load in the contact phase rather than a gripper fault. The gripper and arm behave the same in free space, and finger positions are identical to training until t≈100 (q0/q1 0.0313/−0.0269 vs 0.0316/−0.0270). They separate during the pull phase: target q0 climbs to 0.039 while training stays at 0.026. Handle crossings (handle > 0.5) are late by a few steps in many target episodes, and the hinge opening from 0.05 to 0.3 rad takes about 10% longer in the target. To test the load idea against the data, I'll measure the arm's response per unit command in phases: free approach (t<40), handle contact (60–150) and pulling (150–260). If load is higher, joint displacement per commanded step will drop in the contact phases only. I'll also check how often arm actions are at the clip bound (|a| ≥ 0.99) in those phases, since that decides whether larger actions could even help.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def phase_gain(O,A,t0,t1):
    q=O[:,:,F['joint_pos']]; out=[]
    for j in range(7):
        dq=(q[:,t0+1:t1+1,j]-q[:,t0:t1,j]); dqp=(q[:,t0:t1,j]-q[:,t0-1:t1-1,j])
        cmd=0.05*np.clip(A[:,t0:t1,j],-1,1); cmdp=0.05*np.clip(A[:,t0-1:t1-1,j],-1,1)
        M=np.c_[dqp.ravel(),cmd.ravel(),cmdp.ravel()]
        c,_,_,_=np.linalg.lstsq(M,dq.ravel(),rcond=None); out.append(c)
    return np.array(out)
# only episodes that are 'active' in the contact phases: use all, but compare matched sets
sets={'train100':(tr['obs'],tr['actions']),'train20':(O_tr,A_tr),'target':(O_tg,A_tg)}
for (t0,t1) in [(5,40),(60,150),(150,260)]:
    print('phase',t0,t1,' coefs [mom, cmd_t, cmd_t-1] per joint; summary: DC gain = (c1+c2)/(1-c0)')
    for nm,(O,A) in sets.items():
        c=phase_gain(O,A,t0,t1); dc=(c[:,1]+c[:,2])/(1-c[:,0])
        print('  %-9s cmd_t:'%nm,c[:,1].round(2),' DC gain:',dc.round(2), ' mean DC %.3f'%dc.mean())
# action saturation and magnitude by phase
for (t0,t1) in [(5,40),(60,150),(150,260),(260,500)]:
    for nm,(O,A) in sets.items():
        a=np.abs(A[:,t0:t1,:7]); print('phase',t0,t1,nm,'mean |a| per joint',a.mean((0,1)).round(2),' frac |a|>=0.99: %.3f'%((a>=0.99).mean()))
# ratio of eef-displacement per step relative to command magnitude in contact phase
for nm,(O,A) in sets.items():
    ep=O[:,:,F['eef_pos']]; v=np.linalg.norm(ep[:,61:151]-ep[:,60:150],axis=2).mean(); print(nm,'mean eef step size (m) t60-150: %.5f'%v, ' mean |a|: %.3f'%np.abs(A[:,60:150,:7]).mean())
```