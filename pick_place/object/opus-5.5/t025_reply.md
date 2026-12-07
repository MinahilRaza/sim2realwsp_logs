HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The gripper check shows the finger target uses the integrator after the current action (R² 0.94, against 0.51 before it), so I'll use shift=1. The rollout crashed on a name clash again: the module-level `A` returned by rollout overwrote the DH parameter list `A` used by FK. I'll rename the DH constants to private names and redefine FK, then rerun the same validation of the approach model against recorded first closures in training. The success criterion is unchanged: closure step within about ±3 and closure height within about ±5 mm.

```python
_DH_A = [0,0,0,0.0825,-0.0825,0,0.088]; _DH_D=[0.333,0,0.316,0,0.384,0,0]; _DH_AL=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def fk_flange(q):
    T=np.eye(4)
    for i in range(7): T=T@dh(_DH_A[i],_DH_D[i],_DH_AL[i],q[i])
    return T@dh(0,0.107,0,0)
A=_DH_A; D=_DH_D; AL=_DH_AL
res=[]
for e in range(0,100,2):
    o=tr['obs'][e]; a=tr['actions'][e]; g=o[:,60]-o[:,61]; tc=np.argmax((g<0.06)&(np.arange(500)>30))
    if tc<40: continue
    Zr,GOr,Ar=rollout(W_orig,o,a,tc-25,40,shift=1)
    k=np.argmax(GOr<0.06)
    res.append((e,tc,tc-25+k if k>0 else -1,o[tc,51],Zr[k] if k>0 else np.nan, o[tc,51]-o[tc,9]))
res=np.array(res); ok=res[:,2]>0
print('n',len(res),'predicted closure found',ok.mean())
print('step err mean %.2f sd %.2f'%((res[ok,2]-res[ok,1]).mean(),(res[ok,2]-res[ok,1]).std()), ' height err mean %.4f sd %.4f'%((res[ok,4]-res[ok,3]).mean(),(res[ok,4]-res[ok,3]).std()))
print(np.round(res[:12],4))
```