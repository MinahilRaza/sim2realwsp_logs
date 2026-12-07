HYPOTHESIS: the target applies all commands, the gripper included, with a 2-step delay (and the arm has lower stiffness), and the policy uses its own dynamic inputs (joint_vel, joint_acc, gripper_qvel, gripper_qpos) as a short-term memory of its previous commands; with a longer lag between command and observed effect this internal loop mismatches and chatters, which feeds into the arm commands and the stall.

The gripper response regression gives the same gain in both environments (0.036-0.037 per unit command) but the best delay is 0 in training and 2 in the target (rms 0.63 against 0.79-0.93 mrad). So the gripper has just the delay and no gain change; this separates a delay (affecting everything) from a stiffness change (arm only). In the target stall the gripper shows a period-6 limit cycle (finger-2 position oscillating between -0.0379 and -0.0333, a_grip swinging from -0.68 to +0.34, with arm commands swinging with it), whereas in training episode 11 the same stall is perfectly still (finger at rest, a_grip = -0.36). Next I'll measure the signed self-feedback of the policy: the average sensitivity of each action to its own measured velocity, and the gripper command's sensitivity to the finger signals, to see how strongly the policy relies on this loop.

```python
def fd_signed(S, cols, eps_frac=0.05):
    out=np.zeros((8,len(cols)))
    for k,j in enumerate(cols):
        h=max(sd[j]*eps_frac,1e-9)
        Sp=S.copy(); Sp[:,j]+=h; Sm=S.copy(); Sm[:,j]-=h
        out[:,k]=((policy_forward(W,Sp)[5]-policy_forward(W,Sm)[5])/(2*h)).mean(0)   # signed mean d(preclip out)/d(raw obs)
    return out
# use unclipped output derivative; but also derivative of clipped output (more relevant): 
def fd_signed_clipped(S, cols, eps_frac=0.05):
    out=np.zeros((8,len(cols)))
    for k,j in enumerate(cols):
        h=max(sd[j]*eps_frac,1e-9)
        Sp=S.copy(); Sp[:,j]+=h; Sm=S.copy(); Sm[:,j]-=h
        out[:,k]=((np.clip(policy_forward(W,Sp)[5],-1,1)-np.clip(policy_forward(W,Sm)[5],-1,1))/(2*h)).mean(0)
    return out
vcols=list(range(35,42)); 
Dv=fd_signed_clipped(S,vcols)
print('d a_i / d vel_j (per rad/s), diag (self):', np.diag(Dv[:7]).round(2))
print('full 7x7 d a / d vel:\n', Dv[:7].round(2))
gcols=[60,61,62,63]
Dg=fd_signed_clipped(S,gcols)
print('d a_grip/d [gq0,gq1,gv0,gv1] (per unit):', Dg[7].round(2))
print('d a_arm_j / d [gq0,gq1,gv0,gv1]:\n',Dg[:7].round(2))
acols=list(range(42,49)); Da=fd_signed_clipped(S,acols)
print('d a_i/ d acc_i (per rad/s^2) diag:', np.diag(Da[:7]).round(3))
print('sd vel',sd[35:42].round(3),' sd acc',sd[42:49].round(3), 'sd gq',sd[60:62].round(4),'sd gv',sd[62:64].round(4))
```