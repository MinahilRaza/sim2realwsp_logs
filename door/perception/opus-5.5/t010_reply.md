HYPOTHESIS: The policy steers the gripper to an observed handle_to_eef set point (x error ≈ +0.024 m) before sweeping in −y past the handle. The target sensor's constant +1 cm x bias makes it stop about 1 cm short in true x (true x error ≈ 0.013 instead of 0.024). The fingers then hit the handle at y ≈ −0.04 and stall, the same collision behind the rare training failure ep 9.

The matched approach states support this strongly. At t=36, training episodes have a true x error of 0.021–0.030. Target episodes have 0.012–0.018, about 1 cm less, matching the sensor bias. Every target episode with x36 ≲ 0.015 stalls at y ≈ −0.04 (failures 5, 7, 9, 11, 19; late successes 0, 8, 16). Those with x36 ≳ 0.018 mostly pass. Training's only stall-type failure (ep 9) also had x36 = 0.009. Next: (1) check that the bias is fixed in the world frame rather than rotating with the door; (2) estimate the eef Jacobian from data (eef displacement against joint displacement) to translate action changes into Cartesian motion; (3) run the counterfactual on target approach states (t=15–40) with the bias removed from the inputs. If the corrected actions systematically move the eef further in −x (larger true x error) by an amount consistent with ~1 cm, that confirms the bias as the causal path. A world-frame bias also means a constant input-layer correction is exactly right for every door rotation.

```python
# (1) bias frame: per-episode bias vs door rotation proxy (angle of true handle offset)
b_ep = res[:,1:4]; ang = np.arctan2(true_off[:,1],true_off[:,0])
print('corr(by, ang)=%.2f  slope by/ang=%.4f  (door-frame 1cm along x would give slope ~0.01)'%(np.corrcoef(b_ep[:,1],ang)[0,1], np.polyfit(ang,b_ep[:,1],1)[0]))
print('corr(bx, ang)=%.2f'%np.corrcoef(b_ep[:,0],ang)[0,1])
# (2) Jacobian from data: d eef ~ J dq in approach phase (train eps, t 10..45)
Q=[];P=[]
for i in range(100):
    q=o_tr[i,10:46,14:21]; p=o_tr[i,10:46,49:52]
    Q.append(np.diff(q,axis=0)); P.append(np.diff(p,axis=0))
Q=np.concatenate(Q);P=np.concatenate(P)
J,_,_,_=np.linalg.lstsq(Q,P,rcond=None); J=J.T
pred=Q@J.T; print('Jacobian fit R2 per axis', 1-((P-pred)**2).sum(0)/((P-P.mean(0))**2).sum(0))
print('J (3x7):\n',J.round(3))
# action -> dq over next step: regress dq(t->t+1) on a(t) and qvel(t)
A=[];D=[];V=[]
for i in range(100):
    A.append(tr['actions'][i,10:45,:7]); D.append(o_tr[i,11:46,14:21]-o_tr[i,10:45,14:21]); V.append(o_tr[i,10:45,35:42])
A=np.concatenate(A);D=np.concatenate(D);V=np.concatenate(V)
gains=[np.linalg.lstsq(np.c_[A[:,j],V[:,j]],D[:,j],rcond=None)[0] for j in range(7)]
print('dq = g_a*a + g_v*qvel per joint:', np.array(gains).round(4))
```