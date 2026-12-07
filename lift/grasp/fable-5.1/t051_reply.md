HYPOTHESIS: The target's rigid contacts expose the under-gained learned reach (eef tracks only ~0.28 of the cube's x displacement and ~0.72 of its y displacement at closing, with 4–5 mm biases), so fingers meet yawed cubes ~1 cm off-centre and wedge on a corner or spin the cube out; the gripper itself responds within 2 steps to the sign/magnitude of a7, so closing timing is set directly by the policy's a7 output.

The gripper reconstruction shows no slow ramp: finger motion begins exactly 2 steps after a7 turns positive in all 100 training episodes, closing at ~4 mm/step, so the earlier "integrated sign" note was wrong in detail (latency 2 steps, magnitude matters a little) and the closing moment is whatever the policy decides. To fix the reach gain without disturbing the closing criterion, I need to know which input pathway drives the lateral steering (cube_pos vs gripper_to_cube) and which drives the a7 decision: if steering runs mainly through cube_pos while closing runs through gripper_to_cube, exaggerating the perceived cube displacement in the cube_pos columns alone would strengthen tracking while leaving the "close when truly near" criterion intact. I will measure the sensitivities of the lateral command and of a7 to perturbations of each pathway at several approach times, check the linearity of eef_y(88) in cube_y across the training set (needed to extrapolate α' ≈ k·α), and compute how far out of the training distribution exaggerated inputs would fall. A clean split (steering via cube_pos, closing via g2c) with a linear eef/cube relation would support that edit; strong a7 sensitivity to cube_pos would argue against it.

```python
def pert(o,cols,d):
    p=o.copy(); p[...,cols]+=d; return p
print("sensitivities (per mm of perturbation), mean over 100 eps")
print(" t | cmd_y via cube_pos_y | cmd_y via g2c_y || cmd_x via cube_pos_x | via g2c_x || da7 via cube_pos_y(+10mm) | via g2c_y(+10mm) | via g2c_z(+10mm) | via cube_pos_z(+10mm)")
for t in [40,60,80,86,90,94]:
    ob=otr[:,t]; a0=policy_act(W,ob); b0_=deef(a0)
    cy=(deef(policy_act(W,pert(ob,[1],0.01)))[:,1]-b0_[:,1]).mean()/10
    gy=(deef(policy_act(W,pert(ob,[8],0.01)))[:,1]-b0_[:,1]).mean()/10
    cxx=(deef(policy_act(W,pert(ob,[0],0.01)))[:,0]-b0_[:,0]).mean()/10
    gxx=(deef(policy_act(W,pert(ob,[7],0.01)))[:,0]-b0_[:,0]).mean()/10
    d7c=(policy_act(W,pert(ob,[1],0.01))[:,7]-a0[:,7]).mean(); d7g=(policy_act(W,pert(ob,[8],0.01))[:,7]-a0[:,7]).mean()
    d7gz=(policy_act(W,pert(ob,[9],0.01))[:,7]-a0[:,7]).mean(); d7cz=(policy_act(W,pert(ob,[2],0.01))[:,7]-a0[:,7]).mean()
    print("%3d | %.4f | %.4f || %.4f | %.4f || %+.3f | %+.3f | %+.3f | %+.3f  (mean a7 %.2f)"%(t,cy,gy,cxx,gxx,d7c,d7g,d7gz,d7cz,a0[:,7].mean()))
# a7 sensitivity sign-wise: fraction of eps where a7 flips positive with perturbation of g2c (smaller perceived distance -> closes?)
ob=otr[:,86]; a0=policy_act(W,ob)
for cols,d,nm in [([7,8],-ob[:,7:9],"g2c_xy->0"),([7,8],0.5*ob[:,7:9],"g2c_xy*1.5"),([0,1],0.5*(ob[:,0:2]-mean[0:2]),"cube_pos_xy dev*1.5"),([9],-ob[:,9],"g2c_z->0")]:
    p=ob.copy(); p[:,cols]=p[:,cols]+d; a1=policy_act(W,p)
    print("t=86 %-22s: mean a7 %.2f -> %.2f ; frac a7>0 %.2f -> %.2f"%(nm,a0[:,7].mean(),a1[:,7].mean(),(a0[:,7]>0).mean(),(a1[:,7]>0).mean()))
# linearity of eef_y(88) in cube_y
cy0=otr[:,0,1]*1000; ey=otr[:,88,46]*1000; order=np.argsort(cy0)
for lo,hi in [(-35,-15),(-15,-5),(-5,5),(5,15),(15,35)]:
    m_=(cy0>=lo)&(cy0<hi); print("cube_y in [%d,%d): n=%d  mean cube_y %.1f  mean eef_y %.1f  mean off_y %.1f"%(lo,hi,m_.sum(),cy0[m_].mean(),ey[m_].mean(),(cy0-ey)[m_].mean()))
print("cube_pos y norm: mean %.4f std %.4f -> cube_y=+30mm is %.2f sigma; x1.4 -> %.2f sigma; clip_obs=%s"%(mean[1],std[1],(0.030-mean[1])/std[1],(mean[1]+1.4*(0.030-mean[1])-mean[1])/std[1],NORM['clip_obs']))
```