HYPOTHESIS: the target gripper's finger force limit is far lower, so when the fingers open with the lever tip already inside finger 1's sweep (hand descended too far before opening) the finger cannot shove the lever and the hand wedges; episodes where the tip is still below the pads or more centred when the fingers pass open fully

World-frame offsets (hy≈−0.024) do not separate wedged from successful target grasps, so I now express the handle offset in the gripper frame (y along the finger axis, z along the approach axis = how deep the tip is between the fingers) at the moments finger 1 crosses 0.015 and 0.025; a wedge should coincide with the tip being at pad depth and within finger 1's sweep. I also redo the lever-geometry fit restricted to steps with the door still closed so the pivot/radius is meaningful.

```python
# lever geometry fit with door closed
o=tr['obs'][5]; hq=o[:,13]; m=(hq>0.05)&(hq<1.2)&(o[:,6]<0.003); idx=np.where(m)[0]
hp=o[idx,3:6]; th=hq[idx]; A=np.stack([np.ones_like(th),np.cos(th),np.sin(th)],1)
coef,_,_,_=np.linalg.lstsq(A,hp,rcond=None); c,u,v=coef
print('n=',len(idx),'pivot c=',np.round(c,3),' u=',np.round(u,3),' v=',np.round(v,3),' |u|=%.3f |v|=%.3f'%(np.linalg.norm(u),np.linalg.norm(v)))
print('site at angle0', np.round(c+u,3), 'door_pos', np.round(o[0,0:3],3), 'eef at t=0', np.round(o[0,49:52],3))
def gf_offsets(o,thr):
    q0=o[:,60]; t=np.argmax((q0>thr)&(np.arange(500)>25)); R=quat_to_R(o[t,52:56]); loc=R.T@o[t,10:13]
    return t, loc, o[t,13]
print('target: ep | at q0>0.015: t, gripper-frame handle offset (x,y,z), handle angle | at q0>0.025 | q0max succ')
for e in range(20):
    t1,l1,h1=gf_offsets(tg['obs'][e],0.015); t2,l2,h2=gf_offsets(tg['obs'][e],0.025)
    print(f'{e:2d} | {t1:3d} {np.round(l1,3)} {h1:+.3f} | {t2:3d} {np.round(l2,3)} {h2:+.3f} | {S_tg[e,5]:.3f} {int(tg["success"][e])}')
L_tr=np.array([gf_offsets(tr['obs'][e],0.015)[1] for e in range(100)])
print('train at q0>0.015: gripper-frame offset mean',np.round(L_tr.mean(0),3),'std',np.round(L_tr.std(0),3),'min y %.3f max y %.3f min z %.3f max z %.3f'%(L_tr[:,1].min(),L_tr[:,1].max(),L_tr[:,2].min(),L_tr[:,2].max()))
```