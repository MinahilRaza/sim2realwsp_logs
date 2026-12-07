HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The joint table explains the clipping problem: joint 1 (shoulder pitch) at −1 gives +24 mm/step up with 9.5 mm/step inward, the elbow term of the pseudo-inverse direction cancels the inward motion but pushes down/outward when driven past saturation. For a hop, a slightly inward lift-off is actually desirable (the subsequent free descent, slope ~2 out per 1 down, then yields a small net outward creep of ~1.5× the hop height), so a clipping-robust gate output that drives joint 1 to saturation (−2.5 added, overriding the policy's +1.3 pre-clip push) and leaves the other joints to the policy should give a fast, nearly vertical lift-off. I now compare, on the gate-on stall states, the net intended (out, side, up) motion for: the pseudo-inverse direction (v=50), joint-1-only (−2.5), joint-1 plus wrist (joint 5 +0.8), and joint-1 plus partial elbow compensation, and pick the one with a fast upward lift-off and small horizontal motion.

```python
def build_dir(Dv0, Dv1, band=(-0.030,-0.010), vthr=-0.006, K=400.0, Kv=200.0, Kp=300.0, G=3.0, lift_thr=0.92):
    Wn={n:a.copy() for n,a in Wo.items()}
    for u in [A0,B0,C0,A1,B1,C1,LU]:
        Wn['b1'] += Wn['W1'][:,u]*m0[u]; Wn['W1'][:,u]=0.0; Wn['W0'][u,:]=0.0; Wn['b0'][u]=0.0
    for g in [G0,G1]:
        Wn['b2'] += Wn['W2'][:,g]*m1[g]; Wn['W2'][:,g]=0.0; Wn['W1'][g,:]=0.0; Wn['b1'][g]=0.0
    for u,col,sign,thr in [(A0,15,+1,band[0]),(B0,15,-1,band[1]),(A1,18,+1,band[0]),(B1,18,-1,band[1])]:
        Wn['W0'][u,col]=K*sign*sd[col]; Wn['b0'][u]=K*sign*(mu[col]-thr)
    for u,cols,Jz in [(C0,slice(40,47),Jz0m),(C1,slice(90,97),Jz1m)]:
        Wn['W0'][u,cols]=Kv*Jz*sd[cols]; Wn['b0'][u]=Kv*(Jz@mu[cols]-vthr)
    Wn['W0'][LU,2]=-Kp*sd[2]; Wn['b0'][LU]=Kp*(lift_thr-mu[2])
    for g,units in [(G0,[A0,B0,C0,LU]),(G1,[A1,B1,C1,LU])]:
        Wn['W1'][g,units]=G; Wn['b1'][g]=-3*G
    Wn['W2'][0:7,G0]=Dv0/2; Wn['b2'][0:7]+=Dv0/2
    Wn['W2'][8:15,G1]=Dv1/2; Wn['b2'][8:15]+=Dv1/2
    return Wn
def net_stall(Wt):
    _,_,_,_,h1n,outn=policy_forward(Wt,Ostall); gact=np.where(which_s==0,h1n[:,G0],h1n[:,G1]); onm=gact>0
    res=[]
    for n,(i,t,which) in enumerate(stall):
        a=np.clip(outn[n],-1,1); sl=slice(0,7) if which==0 else slice(8,15)
        q=o_tg[i,t,19:26] if which==0 else o_tg[i,t,69:76]; J=jac(q,B0 if which==0 else B1, np.pi/2 if which==0 else -np.pi/2)
        res.append(to_frame(o_tg,i,t,which,J@(0.05*a[sl])))
    res=np.array(res)*1000
    return onm,res
cands={'pinv v=50': ((0.05/0.05)*D0, (0.05/0.05)*D1),
       'joint1 -2.5': (np.array([0,-2.5,0,0,0,0,0.]), np.array([0,-2.5,0,0,0,0,0.])),
       'joint1 -2.5, wrist5 +0.8': (np.array([0,-2.5,0,0,0,0.8,0.]), np.array([0,-2.5,0,0,0,0.8,0.])),
       'joint1 -2.5, elbow3 -0.4': (np.array([0,-2.5,0,-0.4,0,0,0.]), np.array([0,-2.5,0,-0.4,0,0,0.])),
       'joint1 -3.5': (np.array([0,-3.5,0,0,0,0,0.]), np.array([0,-3.5,0,0,0,0,0.]))}
for name,(d0,d1) in cands.items():
    Wt=build_dir(d0,d1); onm,res=net_stall(Wt)
    for which in [0,1]:
        m=onm&(which_s==which)
        print(f'{name:28s} arm{which}: net (out,side,up) mean {res[m].mean(0).round(1)}, up pct10/50/90 {np.percentile(res[m,2],[10,50,90]).round(1)}, frac up>5mm {np.mean(res[m,2]>5):.2f}')
```