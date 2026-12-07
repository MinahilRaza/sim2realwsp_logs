HYPOTHESIS: The target carton is shorter in the vertical direction only (same cross-section, origin 6.2 cm rather than 8.1 cm above the floor), and the policy's height-blind closing catches it at or above the top edge, so the grasp pinches the ridge, tips the carton, or loses it during the lift.

The carton lying on its side rests at z = 0.838 in both environments, so the cross-section and the floor are unchanged; only the standing height differs. The finger gap during grasp has a new low tail in the target (5-25% quantiles 1.5-2.0 cm against 3.6-4.1 cm in training), which is the fingers pinching the thin top ridge. My first-contact detector in the last run was wrong: it used the settled position as reference but started from step 0, where the carton is still dropping, so that table is void. The only reliable column is that joint trajectories diverge between matched seeds at steps 14-60, before contact. So the policy does react to the lower carton it observes. Now I will measure the carton extent directly: the grip-site position in the carton's own frame whenever both pads touch gives the range of heights at which a real two-pad contact exists. I will also redo the matched-seed comparison with a correct contact detector. If the top is about 5.7 cm above the origin, target grasps should never appear above roughly that, while training grasps reach about 7 cm.

```python
def quat_to_R(q):
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    R = np.empty(q.shape[:-1]+(3,3))
    R[...,0,0]=1-2*(y*y+z*z); R[...,0,1]=2*(x*y-z*w); R[...,0,2]=2*(x*z+y*w)
    R[...,1,0]=2*(x*y+z*w); R[...,1,1]=1-2*(x*x+z*z); R[...,1,2]=2*(y*z-x*w)
    R[...,2,0]=2*(x*z-y*w); R[...,2,1]=2*(y*z+x*w); R[...,2,2]=1-2*(x*x+y*y)
    return R
for name,d in (('train',tr),('target',tg)):
    obs = d['obs']; g = d['phases'][:,:,1]
    o1 = obs[:,1:][g[:,:-1]]                       # observation after the step where grasp holds
    Rm = quat_to_R(o1[:,10:14]); rel = o1[:,49:52]-o1[:,7:10]
    loc = np.einsum('nji,nj->ni', Rm, rel)         # grip site in carton frame
    gap = o1[:,60]-o1[:,61]
    print(name, 'n grasp steps', len(loc), 'carton-frame z of grip site: quantiles 1,5,50,95,99,100%:', np.round(np.quantile(loc[:,2],[.01,.05,.5,.95,.99,1.0]),4),
          '| horiz offset median %.3f'%np.median(np.linalg.norm(loc[:,:2],axis=1)))
    for lo,hi in ((-0.1,0.02),(0.02,0.035),(0.035,0.045),(0.045,0.055),(0.055,0.065),(0.065,0.1)):
        m = (loc[:,2]>=lo)&(loc[:,2]<hi)
        if m.sum(): print('    carton-z in [%.3f,%.3f): n %5d  gap median %.4f  (5%%,95%%) %.4f %.4f'%(lo,hi,m.sum(),np.median(gap[m]),*np.quantile(gap[m],[.05,.95])))
# corrected matched-seed comparison
def first_move(d,e):
    p = d['obs'][e][:,7:10]; ref = p[5]
    m = np.where(np.linalg.norm(p[6:]-ref,axis=1)>0.002)[0]
    return int(m[0])+6 if len(m) else 499
rows=[]
for e,s in enumerate(seeds):
    et = trseed.index(s); ot = tr['obs'][et]; og = tg['obs'][e]
    c_tr, c_tg = first_move(tr,et), first_move(tg,e)
    # step where the gripper command first goes positive
    k_tr = int(np.argmax(tr['actions'][et][:,7]>0)); k_tg = int(np.argmax(tg['actions'][e][:,7]>0))
    rows.append((s, bool(tg['success'][e]), bool(tr['success'][et]), k_tr, k_tg, c_tr, c_tg,
                 ot[k_tr,51], og[k_tg,51], ot[c_tr-1,51], og[c_tg-1,51], ot[c_tr-1,51]-ot[c_tr-1,9], og[c_tg-1,51]-og[c_tg-1,9]))
df = pd.DataFrame(rows, columns=['seed','tg_succ','tr_succ','close0_tr','close0_tg','move_tr','move_tg','eefz_close0_tr','eefz_close0_tg','eefz_move_tr','eefz_move_tg','h_move_tr','h_move_tg'])
print(df.round(3).to_string())
print('mean eef z at carton first move: train %.3f target %.3f ; h: train %.3f target %.3f'%(df.eefz_move_tr.mean(), df.eefz_move_tg.mean(), df.h_move_tr.mean(), df.h_move_tg.mean()))
```