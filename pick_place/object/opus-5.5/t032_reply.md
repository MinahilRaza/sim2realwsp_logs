HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's descent is a feed-forward motor program, with vertical speed nearly independent of hand height and the close committed on cues other than height, so in the target it commits at the training time and height, which is on or above the short carton's top.

The IK height sweep settles it. Moving the hand ±8 cm at fixed carton barely changes the commanded vertical motion (−7.7 mm/step at every height, 20 steps before commit). The grip command depends on height only weakly and in the "wrong" direction: lower hands close slightly sooner (+0.33 vs +0.13 at −4 cm, 3 steps before commit). So a virtual-height input re-mapping cannot deepen the grasp much, and the earlier model gain came from other, minor effects. I need to know which inputs actually drive the descent speed and the close commit. I'll run a per-input sensitivity scan at commit-aligned approach states. Each normalised input is perturbed by +0.25 sd, and I record the change in commanded vz and grip, grouped by field. The fix should then target that pathway, for example by making the descent or commit read the carton-relative height.

```python
Os=np.array([tr['obs'][e, commit_idx(tr['actions'][e,:,7])+r] for e in sel_eps for r in (-12,-6,-2)])
a0=policy_act(W_orig,Os); v0=cmd_disp(Os,a0)
sens=np.zeros((64,2))
for i in range(64):
    O2=Os.copy(); O2[:,i]+=0.25*sd[i]; a2=policy_act(W_orig,O2); v2=cmd_disp(O2,a2)
    sens[i]=[1000*(v2[:,2]-v0[:,2]).mean(), (a2[:,7]-a0[:,7]).mean()]
names=[]
for k,s in OBS_FIELDS.items():
    for j in range(s.start,s.stop): names.append(f'{k}[{j-s.start}]')
order=np.argsort(-np.abs(sens[:,0]))
print('top vz sensitivities (mm/step per +0.25sd):'); print([(names[i], round(sens[i,0],2)) for i in order[:14]])
order=np.argsort(-np.abs(sens[:,1]))
print('top grip sensitivities (per +0.25sd):'); print([(names[i], round(sens[i,1],3)) for i in order[:14]])
print('sd of milk_to_eef', sd[0:3], 'eef z sd', sd[51])
```