HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube (stalls, sag; addressed by Fix A, saved), and heavy cubes fall out of the first grasp more often. The policy then frequently deadlocks with a closed, empty gripper instead of reopening and regrasping.

Fix A is saved and backed up, and the notes record the diagnosis. Now the deadlock. When the fingers close fully on nothing (w ≈ 0.001), the policy sometimes keeps a7 positive indefinitely (5 training failures, target ep 15) and sometimes reopens within ~20 steps (training ep 15 at t≈321-341). I will segment every "closed and empty" episode stretch (w < 0.01, cube resting on the table, gripper away from it) in both datasets. For each stretch I will record its length, mean a7, and whether the gripper eventually reopened, plus summary features (height, distance to cube, offset direction). Then I will compare recovered and deadlocked stretches. A clear separating feature, for example gripper height or distance, would show which input reading keeps the policy convinced it is still holding the cube.

```python
def empty_segments(O,A,n,env):
    segs=[]
    for i in range(n):
        w=O[i,:,56]-O[i,:,57]; cz=O[i,:,2]; d=np.linalg.norm(O[i,:,7:10],axis=1)
        m=(w<0.01)&(cz<0.826)&(d>0.03)
        t=0
        while t<500:
            if m[t]:
                s=t
                while t<500 and m[t]: t+=1
                e=t
                reopened = e<500 and (w[min(e+5,499)]>0.02)
                segs.append(dict(env=env,ep=i,start=s,len=e-s,reopened=reopened,a7=A[i,s:e,7].mean(),
                    ez=O[i,s:e,47].mean(), d=d[s:e].mean(), g2cx=O[i,s:e,7].mean(), g2cy=O[i,s:e,8].mean(), g2cz=O[i,s:e,9].mean(),
                    tilt=tilt(O[i,s:e,3:7]).mean()))
            else: t+=1
    return segs
seg=pd.DataFrame(empty_segments(Otr,Atr,100,'train')+empty_segments(Otg,Atg,20,'target'))
seg=seg[seg.len>=3]
pd.set_option('display.width',200)
print(seg.round(3).to_string())
```