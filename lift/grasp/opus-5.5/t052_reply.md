HYPOTHESIS: The target cube is about 3x heavier. Grasps the policy makes across the cube's diagonal (cube yawed about 35-45° relative to the fingers, so they pinch vertical edges) hold a light cube but release a heavy one. Drops and failed lifts in the target therefore concentrate on yaw-misaligned grasps. Arm sag from the payload is a secondary margin issue.

The grasp-geometry analysis found a clear pattern. Every target drop happened at a relative cube-to-gripper yaw of 33-44° (median 39°), against a median of 19° for holds that did not fall. Training drops show the same pattern (median 41° against 14°), but in training these diagonal holds usually last 100-400 steps, while in the target they fail within 10-50 steps. So the heavier cube turns a marginal grasp into a failing one. Next I will tabulate the first grasp of every episode in both environments: relative yaw, whether the cube was dropped or never lifted, and how far the policy rotated the wrist (joint 7) during the approach compared with the yaw correction needed. If drop and failure rates rise steeply with |relyaw| in both environments, and the policy only partially aligns the wrist with the cube, the cause-level fix is to strengthen the policy's own yaw-alignment pathway (cube orientation input → a[6]) so grasps land face-on.

```python
def first_grasp(O,i):
    X=O[i]; w=X[:,56]-X[:,57]
    t_open=np.argmax(w>0.075); 
    tk=np.where((np.arange(500)>t_open)&(w<0.06))[0]
    return tk[0] if len(tk) else None
rows=[]
for nm,O,E,succ in [('tr',Otr,range(100),tr['success']),('tg',Otg,range(20),tg['success'])]:
    for i in E:
        X=O[i]; tk=first_grasp(O,i)
        if tk is None: continue
        cy=np.degrees(yaw_of(X[:,3:7])); gy=np.degrees(yaw_of(X[:,48:52]))
        rel0=((cy[0]-gy[0])+45)%90-45; relk=((cy[tk]-gy[tk])+45)%90-45
        dj7=X[tk,16]-X[0,16]
        lifted_first = (X[tk:tk+60,2]>0.84).any()
        lost = len([1 for (a_,b_) in intervals(X[:,2]>0.835) if b_<500 and b_-a_>=3])
        rows.append((nm,i,rel0,relk,np.degrees(dj7),lifted_first,lost,bool(succ[i])))
G=pd.DataFrame(rows,columns=['env','ep','rel0','relgrasp','dj7deg','lift1st','ndrops','succ'])
G['bad']=(~G.lift1st)|(G.ndrops>0)
G['absrel']=G.relgrasp.abs()
G['bin']=pd.cut(G.absrel,[0,15,30,38,46])
print(G.groupby(['env','bin'])[['bad','succ']].agg(['mean','count']).round(2))
print("corr(rel0, relgrasp) train %.2f; slope %.2f" % (np.corrcoef(G[G.env=='tr'].rel0,G[G.env=='tr'].relgrasp)[0,1], np.polyfit(G[G.env=='tr'].rel0,G[G.env=='tr'].relgrasp,1)[0]))
print("corr(rel0, dj7) train %.2f" % np.corrcoef(G[G.env=='tr'].rel0,G[G.env=='tr'].dj7deg)[0,1])
print(G[G.env=='tg'].round(1).to_string())
```