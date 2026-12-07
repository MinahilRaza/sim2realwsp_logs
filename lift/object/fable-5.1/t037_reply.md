HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on / pinching the top of the wider cube because the policy closes at a height learned for the smaller cube with a lateral offset along the finger axis.

Shifting the perceived gripper_to_cube z does not change the closing decision at all (onset shift stays ≈ −0.5 steps, closing descent speed unchanged), so the grasp-trigger is not driven by that input, and I drop it. Because top-pinches (ep 1's grasp 2 cm below the cube centre, eps 2/6/16/18) are the other target failure mode and the taller cube makes them more likely at the policy's learned closing height, it would be valuable to know what does trigger closing: I will probe the gripper command on pre-onset states against shifts of the individual height-related inputs (eef z alone, cube z alone, both, the consistent posture shift, gripper_to_cube x/y, joint velocities) to find the input whose shift delays closing. If a clean lever exists (e.g. eef z alone), a shift that delays closing by ~2-3 steps (≈0.4 cm deeper grasp, matching the 0.35 cm taller cube) could be justified; if the trigger is entangled, I leave the grasp phase untouched.

```python
pre = []
for i in range(100):
    t = dtr.t[i]
    if pd.isna(t): continue
    t=int(t); pre.append(otr[i,max(0,t-4):t+2])
pre = np.concatenate(pre); print('pre-onset states:', pre.shape, ' mean a7 %.3f  frac a7>0 %.2f' % (act(pre)[:,7].mean(), (act(pre)[:,7]>0).mean()))
def probe(label, fn):
    O2 = pre.copy(); fn(O2); A2 = act(O2); print('  %-32s a7 mean %+.3f  frac>0 %.2f  vz %.5f' % (label, A2[:,7].mean(), (A2[:,7]>0).mean(), vz(A2).mean()))
probe('baseline', lambda O: None)
for d in [-0.01, +0.01]:
    probe('eef z %+.3f' % d, lambda O: O.__setitem__((slice(None),47), O[:,47]+d))
    probe('cube z %+.3f' % d, lambda O: O.__setitem__((slice(None),2), O[:,2]+d))
    probe('g2c z %+.3f' % d, lambda O: O.__setitem__((slice(None),9), O[:,9]+d))
    probe('g2c x %+.3f' % d, lambda O: O.__setitem__((slice(None),7), O[:,7]+d))
    probe('g2c y %+.3f' % d, lambda O: O.__setitem__((slice(None),8), O[:,8]+d))
    def fj(O, d=d):
        dq = Jp[:,2]*d; O[:,10:17]+=dq; O[:,17:24]=np.cos(O[:,10:17]); O[:,24:31]=np.sin(O[:,10:17])
    probe('joints only (vertical %+.3f)' % d, fj)
    def fall(O, d=d): fj(O); O[:,47]+=d; O[:,2]+=d
    probe('consistent shift %+.3f' % d, fall)
probe('joint vel = 0', lambda O: O.__setitem__((slice(None),slice(31,38)), 0.0))
probe('joint acc = 0', lambda O: O.__setitem__((slice(None),slice(38,45)), 0.0))
probe('joint vel x2', lambda O: O.__setitem__((slice(None),slice(31,38)), O[:,31:38]*2))
```