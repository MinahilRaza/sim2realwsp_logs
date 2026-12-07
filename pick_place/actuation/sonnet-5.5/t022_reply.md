HYPOTHESIS: the training policy's velocity and acceleration feedback has a local loop gain above 1 even without delay, at 1.2 to 3.5 at these states, which is why training shows period-2 chatter. With the target's delayed, softer plant the same loop sits at about 1.0 (0.8-1.2) and produces a slow limit cycle. Scaling the dynamic feedback down to s=0.5 puts the target loop at 0.72-0.96, and s=0.3 at 0.7-0.8.

At the oscillating states of target ep 3, the training-plant radius is above 1 at nearly every step, consistent with the observed period-2 chatter. The target-plant radius sits around 1 and above 1 at 9 of the 16 steps checked. Scaling cuts it clearly. Before choosing a strength, I need to know what scaling costs: does it preserve the slow (mean) component of the intended action? I will check this on training observations. I compare 5-step moving averages of the original actions with those of the dynamic-scaled policy, for several s, scaling v and acc together, with and without finger velocity, and for the arm and a7 separately. If the slow component is preserved, the edit removes chatter gain without changing the intended behaviour.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
def scaled_dyn_W(sv=1.0, sa=1.0, sg=1.0, W_in=None):
    """Make the network see joint_vel*sv, joint_acc*sa, gripper_qvel*sg (equivalently shrink the weight columns), mean-corrected."""
    Wn={k:v.copy() for k,v in (W_in or current_weights()).items()}
    W0=Wn['W0']; b0=Wn['b0']; W0o=W0.copy()
    for cols,f in [(range(35,42),sv),(range(42,49),sa),(range(62,64),sg)]:
        for i in cols:
            W0[:,i]=f*W0o[:,i]; b0+=W0o[:,i]*(f-1.0)*m[i]/s[i]
    return Wn
Otr20=O_trall[:, :250]
P0=policy_act(W,Otr20.reshape(-1,64)).reshape(100,250,8)
def lf(P,w=5): return uniform_filter1d(P,size=w,axis=1,mode='nearest')
L0=lf(P0)
print('slow-component agreement with original on TRAIN obs (steps<250), 5-step MA')
print(' config                       arm mean|dMA|  a7 mean|dMA|  a7 MA sign agreement   osc power arm / a7 (win5)')
for nm,(sv,sa,sg) in {'orig':(1,1,1),'v,a x0.7':(.7,.7,1),'v,a x0.5':(.5,.5,1),'v,a x0.3':(.3,.3,1),'v,a x0.5 g x0.5':(.5,.5,.5),'v,a x0.3 g x0.3':(.3,.3,.3),'v,a,g x0':(0,0,0),'a only x0.3':(1,.3,1),'v only x0.3':(.3,1,1)}.items():
    Ws=scaled_dyn_W(sv,sa,sg); P=policy_act(Ws,Otr20.reshape(-1,64)).reshape(100,250,8); L=lf(P)
    print(f' {nm:26s} {np.abs(L[:,:,:7]-L0[:,:,:7]).mean():.3f}         {np.abs(L[:,:,7]-L0[:,:,7]).mean():.3f}        {(np.sign(L[:,:,7])==np.sign(L0[:,:,7])).mean():.3f}              {osc_power(P,5,dims=range(7)):.3f} / {osc_power(P,5,dims=[7]):.3f}')
```