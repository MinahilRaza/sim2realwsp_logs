HYPOTHESIS: the target arm's joint controller has roughly half the gain (steady descent velocity 0.114 vs 0.159 rad/s = 0.72×, accelerations ≈0.5×, dt unchanged at 0.05 s); the policy reads the lower joint velocities as "already decelerating near the cube", so it stops and closes while the gripper is still ~1 cm too high, producing edge grasps that hang the cube below the 4 cm success height or miss it.

The control period is confirmed identical (dq = joint_vel·0.050 in both environments, gripper too), so the difference is a slower arm response: the saturated-command plateau velocity is 0.72× and the transient acceleration 0.5× that of training, consistent with kp≈25 instead of 50 with critical damping (kp/kd ∝ sqrt(kp): 0.707). Since the close decision is velocity-conditioned, the natural, physically justified edit is to make the network read joint velocity (and acceleration) rescaled so that the target arm's motion looks like the training arm's motion for the same commands: scale the joint_vel input columns of W0 by ≈1/0.72 and correct b0 for the normalisation mean. I will first inspect NORM, then run counterfactuals on all target approach-phase observations: for velocity-scale factors 1.0/1.2/1.4/1.6, where (in g2c_z) does a[7] cross +0.5, and how do the arm actions change in approach and hold phases. Confirmation: the close trigger moves to a lower g2c_z (closer to the training −0.005 mean) without large changes to the arm commands.

```python
print({k:(np.asarray(v).shape if hasattr(v,'__len__') else v) for k,v in NORM.items()})
mean=np.asarray(NORM['obs_mean']); var=np.asarray(NORM['obs_var']); eps_=NORM['epsilon']; clip=NORM['clip_obs']
std=np.sqrt(var+eps_)
print('joint_vel mean', mean[31:38].round(4), 'std', std[31:38].round(4))
print('joint_acc mean', mean[38:45].round(3), 'std', std[38:45].round(3))
print('g2c mean', mean[7:10].round(4), 'std', std[7:10].round(4))
print('eef_pos mean', mean[45:48].round(4), 'std', std[45:48].round(4))
print('cube z mean', mean[2].round(4), 'std', std[2].round(4), 'clip', clip)
W0o=load_original('W0'); b0o=load_original('b0')
def scaled_weights(s_vel=1.0, s_acc=1.0):
    Wn={k:load_original(k).copy() for k in NAMES}
    W0=Wn['W0']; b0=Wn['b0']
    for s,sl in [(s_vel, slice(31,38)), (s_acc, slice(38,45))]:
        if s!=1.0:
            cols=W0[:,sl].copy()
            W0[:,sl]=s*cols
            b0+= cols @ ((s-1)*mean[sl]/std[sl])
    return Wn
# check equivalence: scaled weights on obs == original weights on obs with scaled velocities (ignoring clip)
o=tg['obs'][2,100:130]
o2=o.copy(); o2[:,31:38]*=1.4
print('equiv check', np.abs(policy_act(scaled_weights(1.4), o)-policy_act(current_weights(), o2)).max())
# a7 vs time for ep 2, 4 under different velocity scalings
for i in [2,4,0,1]:
    print('ep',i)
    for s in [1.0,1.2,1.4,1.6]:
        a=policy_act(scaled_weights(s), tg['obs'][i,100:160])[:,7]
        print('  s=%.1f'%s, a[::3].round(2))
    print('  g2cz    ', tg['obs'][i,100:160:3,9].round(3))
```