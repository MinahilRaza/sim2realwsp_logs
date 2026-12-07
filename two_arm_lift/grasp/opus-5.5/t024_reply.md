HYPOTHESIS: robot0's gripper is about 2x slower in the target. The only observation that separates "still closing at a 3-4 cm gap" from "closed on the handle at a 3-4 cm gap" is finger velocity (training grasp gaps range from 0.022 to 0.041), and it is 0.55x weaker in the target. So the network starts its planned lift-and-pull arm motion on schedule, before robot0's fingers have closed.

The world positions settle the question. Robot0's arm runs the same planned trajectory in both environments (grip site moves about 4-5 cm up and inward over steps 36-50). In training it drags the gripped pot along; in the target the handle is not yet held, so the grip site simply leaves it. The fitted single-step action map underestimated the motion because the actions act more like velocity commands whose effect accumulates. I will fit a better map: per-step grip-site velocity against a short history of actions (5 lags), from which I take the steady-state gain per unit action. Then I will recompute, for the critical closing windows of target seeds 72, 65, 73 and 79, the predicted robot0 grip-site velocity with the original network and with velocity-input rescales k = 1.8 and 2.5. If the rescale cuts the commanded withdraw/lift velocity during the close substantially (say by more than half), it is a viable fix on its own. If not, the velocity pathway is too weak and I need a stronger lever.

```python
def act_gain(d, nE, robot, lags=5):
    ep = OBS_FIELDS['robot%d_eef_pos'%robot]; ar = slice(0,7) if robot==0 else slice(8,15)
    X=[];Y=[]
    for e in range(nE):
        o=d['obs'][e]; a=d['actions'][e]
        for t in range(30,300):
            X.append(np.r_[np.concatenate([a[t-l,ar] for l in range(lags)]),1]); Y.append(o[t+1,ep]-o[t,ep])
    X=np.array(X);Y=np.array(Y); B,_,_,_=np.linalg.lstsq(X,Y,rcond=None)
    pred=X@B; r2=1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    G = sum(B[l*7:(l+1)*7] for l in range(lags)).T   # steady-state gain (3x7), per step
    return G, r2
G0,rg0 = act_gain(tr,100,0); G1,rg1 = act_gain(tr,100,1)
print('R2',rg0.round(3), rg1.round(3)); print('G0 (mm/step per unit action)\n',(G0*1e3).round(2)); print('G1\n',(G1*1e3).round(2))
W25 = edit_vel(W,2.5)
def win_vel(s, t0, t1, Wk):
    e=list(seeds_tg).index(s); ot=tg['obs'][e,t0:t1]
    a0=np.asarray(policy_act(W,ot)); ak=np.asarray(policy_act(Wk,ot))
    return (a0[:,0:7]@G0.T).mean(0)*1e3, (ak[:,0:7]@G0.T).mean(0)*1e3
for s,(t0,t1) in [(72,(32,42)),(65,(46,58)),(73,(36,52)),(79,(42,54)),(53,(26,34)),(56,(30,44))]:
    v0,v18 = win_vel(s,t0,t1,W18); _,v25 = win_vel(s,t0,t1,W25)
    otr = tr['obs'][s,t0:t1]; atr=np.asarray(policy_act(W,otr))
    print(s,(t0,t1),'orig',v0.round(2),' k1.8',v18.round(2),' k2.5',v25.round(2),' | train twin',(atr[:,0:7]@G0.T).mean(0).round(5)*1e3)
```