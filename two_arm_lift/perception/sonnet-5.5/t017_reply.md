HYPOTHESIS: the pot-position sensor fault (+9.8 mm world-x bias and about 3 mm white noise) shifts where each hand ends up along its handle bar. For robot0 the shift lands in a region where the policy's existing weak "hover with gripper open" mode (5/100 training episodes) becomes much more likely. That accounts for 6 of the 10 target failures (seeds 5, 7, 11, 12, 37, 43).

Training already has the robot0-never-grasps mode (seeds 33, 89, 95, 97, 98). In the target it dominates the failures. If the 20 target rollouts are the first 10 successes and first 10 failures among seeds 0 to 43, the target success rate is about 34/44 ≈ 77%, against 37/44 = 84% in training on the same seeds. That is a moderate drop, but concentrated in robot0 grasps. My pot-frame conversion gave a confusing asymmetry, so I will redo the geometry without yaw conventions. I will take the bar direction v as perpendicular to (handle1 − handle0) in the xy plane, project each robot's hand offset (eef − handle) at grasp onset onto v, and project the +x bias onto v. This gives, for each robot and episode, where along its bar the hand grasps and in which direction the bias pushes it.

```python
def bar_proj(O, r, t_idx_eps):
    out=[]
    for e,t in t_idx_eps:
        h0=f(O[e,t],'handle0_xpos'); h1=f(O[e,t],'handle1_xpos')
        u=(h1-h0)[:2]; u/=np.linalg.norm(u); v=np.array([-u[1],u[0]])
        g=f(O[e,t],'gripper%d_to_handle%d'%(r,r))
        off = -g[:2]@v           # eef - handle along bar
        radial = -g[:2]@u        # along handle0->handle1 axis
        out.append([off, radial, -g[2], bias_vec[:2]@v])
    return np.array(out)
for r in [0,1]:
    pairs=[(e,tr['phase_first_step'][e,2+r]) for e in range(100) if tr['phase_first_step'][e,2+r]>=0]
    a=bar_proj(O_tr,r,pairs)
    print('robot',r,'eef-handle along bar (mm) mean/sd', np.round(a[:,0].mean()*1000,1), np.round(a[:,0].std()*1000,1),
          ' radial', np.round(a[:,1].mean()*1000,1),' z', np.round(a[:,2].mean()*1000,1), ' bias along bar mm mean', np.round(a[:,3].mean()*1000,1), 'corr(off,biasproj)', np.round(np.corrcoef(a[:,0],a[:,3])[0,1],2))
    # sign agreement: does the bias push the hand further from bar center?
    print('   frac where bias pushes outward (same sign as offset):', np.round(np.mean(np.sign(a[:,0])==np.sign(a[:,3])),2))
```