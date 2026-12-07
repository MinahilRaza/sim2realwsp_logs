HYPOTHESIS: the target policy fails because its velocity, acceleration and finger-velocity feedback is a high-gain loop that was tuned for the training plant (no delay, kp 50). With the target's 2-step command delay and softer arm (kp about 20) the same loop becomes a slow limit cycle, with a period of about 12 steps in both the arm and a7, which corrupts approach, grasp, lift and release.

What the last results showed:
- Swapping only the dynamic channels (joint_vel, joint_acc, gripper_qvel) with their matched training values removes nearly all of the action discrepancy.
- Smoothing those channels removes more than half of the slow oscillation in the target actions, while smoothing the positional channels does nothing.
- At the oscillating target states, the local loop gain over the target plant is about 1 and above 1 at many steps. Scaling the dynamic feedback by 0.5 brings it down to about 0.72-0.96, and 0.3 to about 0.7-0.8.
- My last code block crashed only because a loop variable `s` shadowed the normalisation std array. That has nothing to do with the policy.

What I will do now: before saving anything, I need to know what shrinking the dynamic-channel gain costs. I will rerun the corrected block, with unique variable names for the normalisation constants. It compares the slow (5-step moving-average) component of the original actions with that of policies whose v, acc and finger-velocity inputs are scaled, on the 100 training rollouts.

What would confirm or refute this:
- Confirm: the scaled policies keep the slow arm and a7 actions close to the original (small mean |dMA|, high a7 sign agreement) while the fast oscillation power drops. Then shrinking the dynamic gain removes the loop gain without changing the intended behaviour.
- Refute: the slow component also changes a lot at s of 0.3 to 0.5. Then those channels carry real information (for example the arrival cue for the gripper), and I would have to use a gentler or partial edit, or combine it with the 1.4x velocity rescaling.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
OBS_MEAN = np.asarray(NORM['obs_mean'], dtype=np.float64)
OBS_STD = np.sqrt(np.asarray(NORM['obs_var'], dtype=np.float64) + float(NORM['epsilon']))
def scaled_dyn_W(sv=1.0, sa=1.0, sg=1.0, W_in=None):
    """Network sees joint_vel*sv, joint_acc*sa, gripper_qvel*sg: columns scaled and bias corrected for the normalisation mean."""
    Wn={k:v.copy() for k,v in (W_in or current_weights()).items()}
    W0=Wn['W0']; b0=Wn['b0']; W0o=W0.copy()
    for cols,f in [(range(35,42),sv),(range(42,49),sa),(range(62,64),sg)]:
        for i in cols:
            W0[:,i]=f*W0o[:,i]; b0 += W0o[:,i]*(f-1.0)*OBS_MEAN[i]/OBS_STD[i]
    return Wn
print('vel mean (should be ~0):', np.round(OBS_MEAN[35:42],4), ' acc mean', np.round(OBS_MEAN[42:49],4), ' gripper qvel mean', np.round(OBS_MEAN[62:64],4))
Otr20=O_trall[:, :250]
P0=policy_act(W,Otr20.reshape(-1,64)).reshape(100,250,8)
def lf(P,w=5): return uniform_filter1d(P,size=w,axis=1,mode='nearest')
L0=lf(P0)
print('slow-component agreement with original on TRAIN obs (steps<250), 5-step MA')
print(' config                       arm mean|dMA|  a7 mean|dMA|  a7 MA sign agree   osc power arm / a7 (win5)')
for nm,(sv,sa,sg) in {'orig':(1,1,1),'v,a x0.7':(.7,.7,1),'v,a x0.5':(.5,.5,1),'v,a x0.3':(.3,.3,1),'v,a x0.5 g x0.5':(.5,.5,.5),'v,a x0.3 g x0.3':(.3,.3,.3),'v,a,g x0':(0,0,0),'a only x0.3':(1,.3,1),'v only x0.3':(.3,1,1)}.items():
    Ws=scaled_dyn_W(sv,sa,sg); P=policy_act(Ws,Otr20.reshape(-1,64)).reshape(100,250,8); L=lf(P)
    print(f' {nm:26s} {np.abs(L[:,:,:7]-L0[:,:,:7]).mean():.3f}         {np.abs(L[:,:,7]-L0[:,:,7]).mean():.3f}        {(np.sign(L[:,:,7])==np.sign(L0[:,:,7])).mean():.3f}              {osc_power(P,5,dims=range(7)):.3f} / {osc_power(P,5,dims=[7]):.3f}')
```