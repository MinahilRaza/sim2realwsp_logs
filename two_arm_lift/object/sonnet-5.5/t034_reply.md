HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The approach is a velocity-mode "descend until blocked" motion. The saturated shoulder drives both the descent and part of the outward motion, and the remaining lateral alignment is phase-coupled. Neither a uniform up-bias (swallowed by the shoulder clip) nor a weaker shoulder (which also stops the outward motion: at D ≥ 2 robot1 never aligns) gives the flatter path the higher bar needs.

The joint-1 test confirms the coupling. Lowering the shoulder drive slows the descent but also the outward motion. At D = 1-1.5 the target misalignment improves only from -5.2 to about -4.5 cm, and at D ≥ 2 the grippers stop short (radial -6 cm, 34-95% never descend). So the vertical change must come from joints whose action isn't clipped, combined so that the lateral motion and the orientation stay unchanged. I'll compute, per arm, the joint-space direction that raises the gripper purely vertically using only joints 0 and 2-6, leaving the saturated joint 1 alone. I'll check that its norm is reasonable and how often those joints saturate. Then I'll test it as an output bias (X = 5-20 mm) in the surrogate on both geometries. If it works, the target crossing misalignment should shrink markedly.

```python
others=[0,2,3,4,5,6]
U_UP2={}
for r in (0,1):
    qs=slice(19,26) if r==0 else slice(69,76); P=P0 if r==0 else P1
    us=[]
    for q in Sa[::10,qs]:
        J=jac(q,P); Jo=J[:,others]; u=np.zeros(7); u[others]=np.linalg.solve(Jo,np.array([0,0,1,0,0,0])) if np.linalg.cond(Jo)<1e4 else np.linalg.pinv(Jo)@np.array([0,0,1,0,0,0])
        us.append(u)
    us=np.array(us); U_UP2[r]=us.mean(0)
    m=U_UP2[r]/np.linalg.norm(U_UP2[r])
    print('robot',r,'up-dir w/o joint1 (rad/m)',U_UP2[r].round(2),'norm',np.linalg.norm(U_UP2[r]).round(2),'cos spread min',((us@m)/np.linalg.norm(us,axis=1)).min().round(3))
    # Cartesian effect check at hold & lift configs
    for nm,SS in [('lift',Sl[::5]),('hold',Sh[::5])]:
        eff=np.array([jac(q,P)@U_UP2[r] for q in SS[:,qs]])
        print('   effect of unit bias at',nm,'(dx,dy,dz,wx,wy,wz) mean',eff.mean(0).round(2))
def edit_out_bias2(Wd, X_mm):
    W2=copy.deepcopy(Wd); b2=W2['b2'].copy()
    for r in (0,1):
        rows=slice(0,7) if r==0 else slice(8,15); b2[rows]+=U_UP2[r]*(X_mm/1000)/0.05
    W2['b2']=b2; return W2
for X in [5,10,15,20]:
    Wc=edit_out_bias2(Wt,X)
    r1,_,_=crossing_stats(Wc,init_tg,T=80); summarize(r1,f'A2 up {X}mm | TARGET')
    r2,_,_=crossing_stats(Wc,init_tr,T=80); summarize(r2,f'A2 up {X}mm | TRAIN ')
```