HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The t=0 burst is a real side effect: the policy's own shoulder command at t=0 is +1 (swing the arm down to start the reach) and the float flips it to −1 for 1–3 steps in 5/20 target arms (the home-pose hand is 3.1–6.5 cm above the higher target handle, so ~25% of episodes fall in the band at t=0; never in training where it is 5.7–10 cm). A clean, physically meaningful exclusion exists: at t=0 the gripper is still half-open (qpos 0.0208) while at every real stall it is fully open (0.035–0.041), and a "gripper open" condition would also block the float whenever the fingers are closed (holding). Two spare cheap layer-0 units are available (177, 101; removal cost 0.0101, same as the units already used). I will build candidate 3 = candidate 2 + gripper-open units (gq > 0.030, 2 mm transition) feeding the gates (6 conditions, bias −5G), then check: gate activation identical to candidate 2 at all target stall states, t=0 bursts gone, training gate-on rates unchanged or lower, and gate-off action deviation still ≲0.04.

```python
d0_saved = load('W2')[0:7,G0]*2; d1_saved = load('W2')[8:15,G1]*2
print('d0', np.round(d0_saved,2), 'd1', np.round(d1_saved,2))
Q0u, Q1u = 177, 101   # gripper-open units
def build_float2(d0,d1, band=(-0.038,-0.010), vthr=0.006, K=400.0, Kv=200.0, Kp=300.0, Kq=1000.0, gq_thr=0.030, G=4.0, lift_thr=0.92):
    Wn={n:a.copy() for n,a in Wo.items()}
    for u in [A0,B0,C0,Cp0,A1,B1,C1,Cp1,LU,Q0u,Q1u]:
        Wn['b1'] += Wn['W1'][:,u]*m0[u]; Wn['W1'][:,u]=0.0; Wn['W0'][u,:]=0.0; Wn['b0'][u]=0.0
    for g_ in [G0,G1]:
        Wn['b2'] += Wn['W2'][:,g_]*m1[g_]; Wn['W2'][:,g_]=0.0; Wn['W1'][g_,:]=0.0; Wn['b1'][g_]=0.0
    for u,col,sign,thr in [(A0,15,+1,band[0]),(B0,15,-1,band[1]),(A1,18,+1,band[0]),(B1,18,-1,band[1])]:
        Wn['W0'][u,col]=K*sign*sd[col]; Wn['b0'][u]=K*sign*(mu[col]-thr)
    for u,cols,Jz,sign,thr in [(C0,slice(40,47),Jz0m,+1,-vthr),(Cp0,slice(40,47),Jz0m,-1,+vthr),(C1,slice(90,97),Jz1m,+1,-vthr),(Cp1,slice(90,97),Jz1m,-1,+vthr)]:
        Wn['W0'][u,cols]=sign*Kv*Jz*sd[cols]; Wn['b0'][u]=sign*Kv*(Jz@mu[cols]-thr)
    Wn['W0'][LU,2]=-Kp*sd[2]; Wn['b0'][LU]=Kp*(lift_thr-mu[2])
    for u,col in [(Q0u,65),(Q1u,115)]:           # +1 when finger qpos > gq_thr (gripper open)
        Wn['W0'][u,col]=Kq*sd[col]; Wn['b0'][u]=Kq*(mu[col]-gq_thr)
    for g_,units in [(G0,[A0,B0,C0,Cp0,LU,Q0u]),(G1,[A1,B1,C1,Cp1,LU,Q1u])]:
        Wn['W1'][g_,units]=G; Wn['b1'][g_]=-5*G
    Wn['W2'][0:7,G0]=d0/2; Wn['b2'][0:7]+=d0/2
    Wn['W2'][8:15,G1]=d1/2; Wn['b2'][8:15]+=d1/2
    return Wn
W3 = build_float2(d0_saved, d1_saved)
g0_tg3, g1_tg3 = gate_act(O_tg, W3); g0_tr3, g1_tr3 = gate_act(O_tr, W3)
print('gq stats: train col65 quantiles', np.round(np.quantile(O_tr[:,:,65],[0,0.05,0.25,0.5,0.75,1]),4))
print('target gate-on steps cand2 vs cand3 (arm0, arm1):', int((g0_tg>0).sum()), int((g0_tg3>0).sum()), '|', int((g1_tg>0).sum()), int((g1_tg3>0).sum()))
print('train gate-on steps cand2 vs cand3:', int((g0_tr>0).sum()), int((g0_tr3>0).sum()), '|', int((g1_tr>0).sum()), int((g1_tr3>0).sum()))
# where do they differ?
for lab,ga,gb,O in (('tg0',g0_tg,g0_tg3,O_tg),('tg1',g1_tg,g1_tg3,O_tg),('tr0',g0_tr,g0_tr3,O_tr),('tr1',g1_tr,g1_tr3,O_tr)):
    diff = (ga>0)!=(gb>0); idx_ = np.argwhere(diff)
    col = 65 if lab.endswith('0') else 115
    print(lab, 'n differ', len(idx_), 'steps:', sorted(set(idx_[:,1].tolist()))[:15], 'gq at those', np.round(O[idx_[:,0],idx_[:,1],col],4)[:10] if len(idx_) else '')
```