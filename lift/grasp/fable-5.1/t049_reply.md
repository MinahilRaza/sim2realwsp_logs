HYPOTHESIS: The target's rigid contacts expose a systematic under-reach of the learned approach: at finger contact the eef has covered only ~60% of the cube's lateral displacement from the workspace centre (off_x = 0.44·cube_x − 4.6, off_y = 0.34·cube_y + 2.1, R² 0.59/0.80), harmless when fingers sank into the cube in training, but in the target it puts a finger on a corner of yawed cubes (wedge) or spins them (pop-out).

The contact-offset regression shows the offset is mostly not random scatter but proportional to where the cube is (plus a fixed bias), so the arm does not fully track the cube's position; the residual scatter is only 6/3 mm. That suggests a gain-type correction on what the network reads as cube displacement, but before designing it I must know whether the under-reach is a steady-state gain deficit (eef(t) tracks α·cube with α≈0.6 well before closing) or a transient (α still rising when the gripper closes at t≈88, in which case delaying closing would help instead). I will regress eef x/y at each time step on the initial cube position across the 100 training episodes to get α(t), check where the eef is carried during the hold (fixed point vs cube-dependent), and measure the policy's local lateral-command gain to perceived cube displacement with counterfactual perturbations at several approach times. A plateau of α≈0.6 before t_close would confirm a gain deficit that an input-exaggeration edit (W0 columns 0,1 with the matched g2c correction) can address; a rising α would refute it.

```python
cx0=otr[:,0,0]*1000; cy0=otr[:,0,1]*1000
print(" t   alpha_x  R2x  alpha_y  R2y   mean_eef_z  mean|g2c_xy|")
for t in [20,30,40,50,60,70,75,80,85,88,92,96,100,110,130,160,200,300,450]:
    ex=otr[:,t,45]*1000; ey=otr[:,t,46]*1000
    px=np.polyfit(cx0,ex,1); py=np.polyfit(cy0,ey,1)
    r2x=np.corrcoef(cx0,ex)[0,1]**2; r2y=np.corrcoef(cy0,ey)[0,1]**2
    print("%3d  %6.3f %5.2f  %6.3f %5.2f   %.4f   %.1f"%(t,px[0],r2x,py[0],r2y,otr[:,t,47].mean(),np.linalg.norm(otr[:,t,7:9],axis=1).mean()*1000))
# eef position during hold relative to cube init: constant?
print("eef xy at t=300 mean",np.round(otr[:,300,45:47].mean(0)*1000,1),"std",np.round(otr[:,300,45:47].std(0)*1000,1)," cube init mean",np.round(otr[:,0,0:2].mean(0)*1000,1))
print("norm means cube_pos x,y:",mean[0:2],"stds",std[0:2]," g2c means",mean[7:9],"stds",std[7:9])
# local gain of lateral command to perceived cube displacement (perturb cube_pos and g2c consistently)
def perturb_cube(o,dxy):
    p=o.copy(); p[...,0:2]+=dxy; p[...,7:9]+=dxy; return p
for t in [30,50,70,80,88]:
    ob=otr[:,t]; base=deef(policy_act(W,ob))[:,:2]
    gx=(deef(policy_act(W,perturb_cube(ob,np.array([0.01,0]))))[:,0]-base[:,0]).mean()/10  # mm/step per mm
    gy=(deef(policy_act(W,perturb_cube(ob,np.array([0,0.01]))))[:,1]-base[:,1]).mean()/10
    gx2=(deef(policy_act(W,perturb_cube(ob,np.array([-0.01,0]))))[:,0]-base[:,0]).mean()/-10
    # also only cube_pos vs only g2c
    pc=ob.copy(); pc[:,0:2]+=[0.01,0]; pg=ob.copy(); pg[:,7:9]+=[0.01,0]
    gcx=(deef(policy_act(W,pc))[:,0]-base[:,0]).mean()/10; ggx=(deef(policy_act(W,pg))[:,0]-base[:,0]).mean()/10
    print("t=%d: cmd gain x %.3f (neg pert %.3f) y %.3f mm/step per mm | via cube_pos only %.3f, via g2c only %.3f ; mean cmd %s"%(t,gx,gx2,gy,gcx,ggx,np.round(base.mean(0),2)))
```