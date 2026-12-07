HYPOTHESIS: the target cube is ~20% larger; (1) the wider finger spacing while holding is read as "not yet grasped", suppressing the lift command so the heavier cube is held lower and sags below 0.84 m; (2) the policy hardly corrects lateral error along the finger axis during the descent (y gain ≈0.001 vs 0.009 in x), and the resulting ~0.6-1.3 cm offset makes a finger land on the top of the wider cube in ~25% of approaches.

The lateral analysis shows the y (finger-axis) tracking gain during the descent is essentially zero, and 48% of training grasps start with an offset >0.6 cm (21% >1 cm); given the recorded relative yaws, 26% of training approaches would have collided with a 2.45 cm cube — matching the 4/20 top contacts seen in the target. Scaling the gripper_to_cube x,y inputs by 1.5-2 raises the y gain substantially (0.019-0.033) with only small changes to the descent speed and gripper command on descent states, so a lateral-gain edit looks viable as a complement, but I need to know whether the offset is a bias (a deliberate set point) or weak tracking, and whether such scaling would disturb the hold phase (where g2c x ≈ −1.3 cm persists). I will look at the signed y offset distribution and its time course across training episodes, and test the g2c scaling counterfactual on hover and grasp-onset states (change in vertical/lateral command and a7).

```python
# signed y offset (world y, which is ~finger axis since finger axis ~ -y) over time in training
for t in [0,20,40,60,70,80,85]:
    gy = otr[:,t,8]; gx = otr[:,t,7]
    print('t=%3d  g2c x mean %+.4f sd %.4f | g2c y mean %+.4f sd %.4f |y|mean %.4f' % (t, gx.mean(), gx.std(), gy.mean(), gy.std(), np.abs(gy).mean()))
# signed finger-axis offset at grasp onset
sgn=[]
for i in range(100):
    t = dtr.t[i]
    if t is None or np.isnan(t): continue
    t=int(t); fa = finger_axis(otr[i,t,48:52]); g = otr[i,t,7:10]
    sgn.append(np.dot(g[:2], fa[:2]/np.linalg.norm(fa[:2])))
sgn=np.array(sgn); print('signed finger-axis offset at onset: mean %+.4f sd %.4f' % (sgn.mean(), sgn.std()))
# relation of initial cube y to onset offset
print('corr(initial g2c y, onset signed offset):', np.corrcoef(otr[:len(sgn),0,8], -sgn)[0,1].round(2))
# counterfactual scaling of g2c xy on hover states and on grasp-onset states
onset_o = np.array([otr[i,int(dtr.t[i])] for i in range(100) if not pd.isna(dtr.t[i])])
for s in [1.0,1.5,2.0]:
    for name,O in [('train hover',O_hover_tr),('target hover',O_hover_tg),('onset',onset_o)]:
        O2=O.copy(); O2[:,7:9]*=s; A2=act(O2)
        print('scale %.1f %-13s vz=%.5f vxy=(%+.5f,%+.5f) a7=%+.3f mean|da|=%.3f' % (s,name,vz(A2).mean(),*vxy(A2).mean(0),A2[:,7].mean(), np.abs(A2-act(O)).mean()))
```