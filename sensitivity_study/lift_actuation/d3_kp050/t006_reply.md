HYPOTHESIS: The target delays every action by 3 steps (150 ms) and the arm controller is softer (kp about halved, cruise speed ×0.72). The policy's high-gain feedback then enters a delay-induced limit cycle that ruins alignment and gripper timing, so grasps fail and cubes are knocked.

Training approaches are smooth, with j0/j2/j4/j6 actions near 0 apart from fast chatter. In the target the same joints saturate and alternate with a period of about 15–25 steps. In seed 0 the cube is held well once grasped. I will now check whether held cubes are lost through gripper opening commands or through slip under closing, and whether the gripper mechanics and the loaded-arm response differ, so that I don't overlook a mass or friction change. Losses that coincide with negative gripper commands 3–10 steps earlier would support the timing story.

```python
def segs(b):
    b=np.r_[False,b,False].astype(int); d=np.diff(b); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
for nm,D,E in [('target',tg,range(20)),('train',tr,range(100))]:
    tot=0; n_lost=0; info=[]
    for e in E:
        z=D['obs'][e,:,2]-0.8; s=[x for x in segs(z>0.04)]
        for a,b in s:
            tot+=1
            if b<499:
                n_lost+=1; info.append((int(D['seed'][e]),a,b,D['actions'][e,max(0,b-12):b,7].round(1), (D['obs'][e,max(0,b-12):b,56]-D['obs'][e,max(0,b-12):b,57]).round(3)))
    print(nm,'lift segments',tot,'lost',n_lost)
    for x in info[:14]: print(x[0],x[1],x[2],'len',x[2]-x[1],'a7',x[3],'width',x[4])
# gripper fraction closing while lifted
for nm,D,E in [('target',tg,range(20)),('train',tr,range(100))]:
    zz=np.concatenate([D['obs'][e,:,2] for e in E])-0.8; a7=np.concatenate([D['actions'][e,:,7] for e in E])
    print(nm,'held: frac a7>0',(a7[zz>0.04]>0).mean(),'mean a7',a7[zz>0.04].mean())
# timing: first time d<45mm, first close cmd, first lift
for e in range(20):
    for nm,D,i in [('T',tg,e),('R',tr,m[e])]:
        o=D['obs'][i]; d=np.linalg.norm(o[:,O['gripper_to_cube_pos']],axis=1); z=o[:,2]-.8
        f=lambda b: int(np.argmax(b)) if b.any() else -1
        print(nm,int(D['seed'][i]),'succ',bool(D['success'][i]),'first d<30mm',f(d<.03),'first lift>0.04',f(z>.04),'steps lifted',int((z>.04).sum()),'cube moved xy mm',round(1000*np.linalg.norm(o[-1,:2]-o[5,:2]),1), end=' | ')
    print()
```