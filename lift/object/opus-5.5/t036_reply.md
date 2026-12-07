HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the input-reading effects of the bigger cube (net ≈0.031 lift deficit, mostly the wider finger reading) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

E-rescale (amplifying unit 125's own learned output column ×1.53) gives the same carry lift (+0.067) and predicted rise (0.45 cm), but larger, partly lateral action changes in carry (mean |Δa| 0.041 vs 0.027; joint 0 −0.028, joint 4 +0.035, joint 3 opposite in sign to the load). The measured-load direction is the cleaner design. On magnitude: the weight alone explains ~half the sag. The attribution showed the bigger cube's non-positional input differences cost a net 0.031 of lift (fingers +0.045, gripper_to_cube +0.008, velocities +0.006, cube/eef orientation −0.027). Adding that deficit to the anticipation, along the gravity direction only, gives a scale factor s = (0.0692 + 0.031)/0.0692 ≈ 1.45. Next I will build E1s with s computed exactly from those measured numbers and evaluate it per phase in both environments. I will also check action clipping in carry (whether the added term would push joints 1/3/5 past ±1, where it would have no effect) and the predicted rise. I expect a rise of ~0.65 cm, approach unchanged, and few clipped actions; heavy clipping would mean the anticipation cannot act as intended.

```python
def_groups=['gripper_qpos','gripper_to_cube_pos','cube_quat','eef_quat','eef_quat_site','joint_vel','joint_acc','gripper_qvel']
deficit=0.0
for nm in def_groups:
    X=Og_c.copy(); X[:,groups[nm]]+=diff[groups[nm]]; deficit+=lift(policy_act(W0o,X)).mean()-L0
w_lift=dA@Jz; s_fac=(w_lift+deficit)/w_lift
print('weight lift %.4f  net reading deficit %.4f  scale %.3f'%(w_lift,deficit,s_fac))
dA_s=s_fac*dA; print('dA_s',dA_s.round(4))
WE1s=make_E1(dA_s)
pe=phase_eval(WE1s,'E1s'); print(pe.round(4).to_string(index=False))
print('pred rise target %.2f cm, train %.2f cm'%(predicted_rise(WE1s,Og2)*100,predicted_rise(WE1s,Ot2)*100))
for lab,O in [('train carry',Ot_c),('target carry',Og_c)]:
    a0=policy_act(W0o,O); pre=np.asarray(policy_forward(WE1s,O)[5])
    print(lab,'frac |pre-clip|>1 joints1,3,5 orig:',(np.abs(np.asarray(policy_forward(W0o,O)[5])[:,[1,3,5]])>1).mean(0).round(3),' edited:',(np.abs(pre[:,[1,3,5]])>1).mean(0).round(3))
```