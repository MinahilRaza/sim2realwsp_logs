HYPOTHESIS: The target's rigid contacts expose the under-gained learned reach plus a closing latency: the policy decides to close when the eef is aligned with the cube in x (offset −0.4 mm) but the fingers only meet the cube ~5 steps later, by which time the +x sweep (1.2 mm/step) has carried the eef 4–5 mm past it; together with the y under-reach this leaves ~1 cm contact errors that wedge or spin yawed cubes.

The sensitivity analysis shows the pathways are entangled: y steering runs mainly through gripper_to_cube_y (0.03–0.05 mm/step per mm) but a7 also rises with g2c_y (+0.15 per 10 mm), so a gain edit on that column would both steer more and close earlier, with unpredictable closed-loop interaction — I will not gamble on it. The decomposition of the x bias, however, is clean: offset at closing decision −0.4 mm, at contact −4.2 mm, with a 1.2 mm/step sweep over the ~4–5 step gripper latency, i.e. a systematic anticipation error the policy never had to learn under soft contacts. A constant shift of the perceived cube position (cols 0,1 and 7,8 via b0) by δ=(−4.5, +2.4) mm, 0.1–0.2σ in normalised units, would make the policy close one sweep-latency earlier and compensate the mean lag in y. The offline check: on training approach observations the closing decision should move ~3–4 steps earlier (mean t_close 88.6 → ~85) while the predicted contact offset mean goes to ≈0, and actions in all other phases (hold, recovery) should change very little; I compare x-only and x+y variants.

```python
print("clip_obs:",NORM['clip_obs'])
def shifted(Wbase,dx,dy):
    Wn=dict(Wbase); b=Wn['b0'].copy(); W0_=Wn['W0']
    b+= W0_[:,0]*dx/std[0] + W0_[:,7]*dx/std[7] + W0_[:,1]*dy/std[1] + W0_[:,8]*dy/std[8]
    Wn['b0']=b; return Wn
def first_close_t(Wx,obs,E=100):
    ts=[]; dx=[]; dy=[]
    for e in range(E):
        o=obs[e,:130]; a=policy_act(Wx,o); d=np.linalg.norm(o[:,7:10],axis=1)
        c=np.where((a[:-2,7]>0)&(a[1:-1,7]>0)&(a[2:,7]>0)&(d[:-2]<0.03))[0]
        t=c[0] if len(c) else -1; ts.append(t)
        if t>=0:
            v=(o[t,45:47]-o[t-2,45:47])/2  # eef velocity
            dx.append((o[t,7]-5*v[0])*1000); dy.append((o[t,8]-5*v[1])*1000)  # predicted offset at contact (5-step lag)
    ts=np.array(ts); return ts, np.array(dx), np.array(dy)
cands={"A+B":W, "shift x-4.5":shifted(W,-0.0045,0.0), "shift x-4.5 y+2.4":shifted(W,-0.0045,0.0024), "shift x-6":shifted(W,-0.006,0.0)}
Otr_all=otr.reshape(-1,60); a_ref=policy_act(W,Otr_all)
for nm,Wx in cands.items():
    ts,dx,dy=first_close_t(Wx,otr)
    ax=policy_act(Wx,Otr_all); d=np.abs(ax-a_ref)
    # hold-phase change (t>150) and a7 flips
    hold=np.tile(np.arange(500)>150,100)
    print("%-20s: t_close mean %.1f (n=%d); pred contact off x %.1f+-%.1f y %.1f+-%.1f | train mean|da| %.3f, hold mean|da| %.3f, a7 flips %.4f, hold a7 flips %.4f"%(nm,ts[ts>=0].mean(),(ts>=0).sum(),dx.mean(),dx.std(),dy.mean(),dy.std(),d.mean(),d[hold].mean(),(np.sign(ax[:,7])!=np.sign(a_ref[:,7])).mean(),(np.sign(ax[hold,7])!=np.sign(a_ref[hold,7])).mean()))
# sanity: original data t_close & actual contact offsets for reference
print("data: t_close mean 88.6, contact offset x -4.2+-9.5, y 2.4+-6.3")
# target episodes: first-close shift
ts0,_,_=first_close_t(W,otg,20); ts1,_,_=first_close_t(cands["shift x-4.5"],otg,20)
print("target t_close A+B:",ts0); print("target t_close shift:",ts1)
```