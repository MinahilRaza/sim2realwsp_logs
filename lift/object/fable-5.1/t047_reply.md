HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error in the cube's world-y (finger-axis) position because its lateral command weights the arm's own absolute displacement (−0.042/cm) more than the cube's displacement (+0.027/cm), so the arm settles at 64 % of the way from an effective home (y ≈ −1.5 cm) to the cube and fingers land on top of the wider cube for far-+y cubes.

The counterfactuals confirm the mechanism quantitatively: the lateral command responds +0.027 per cm of cube displacement but −0.042 per cm of arm displacement (joints+eef consistent), and the ratio 0.027/0.042 = 0.64 reproduces the observed regression slope 0.639 of arm position on cube position. The principled fix is to make the policy perceive the cube's lateral displacement from the workspace centre amplified by k (consistently in cube_pos y and gripper_to_cube y), so its own 64 % response lands on the cube; k = 1.56 would cancel the error exactly but would also cancel the hover-phase lateral restoring force (cube moves with the arm), so I need to check the hover sensitivities and choose k with margin. I will now (a) validate a quasi-static settle predictor (find the lateral arm displacement at which vy = 0 on late-descent states; for the original net this must reproduce the recorded offsets), (b) measure hover lateral restoring sensitivities, and (c) compute the x-direction analogue.

```python
mu = NORM['obs_mean'] if isinstance(NORM, dict) and 'obs_mean' in NORM else mu
print('mu[0:2]', mu[0:2], 'sd[0:2]', sd[0:2], 'mu[7:9]', mu[7:9], 'sd[7:9]', sd[7:9])
def move_arm(O, dxy):  # shift arm laterally by (dx,dy) consistently: joints, cos/sin, eef, g2c
    O2 = O.copy(); dq = Jp[:,0]*dxy[0] + Jp[:,1]*dxy[1]
    O2[:,45]+=dxy[0]; O2[:,46]+=dxy[1]; O2[:,7]-=dxy[0]; O2[:,8]-=dxy[1]
    for j in range(7):
        O2[:,10+j]+=dq[j]; O2[:,17+j]=np.cos(O2[:,10+j]); O2[:,24+j]=np.sin(O2[:,10+j])
    return O2
def settle_dy(actf, O, grid=np.linspace(-0.03,0.03,61)):
    # per state: lateral y displacement of arm where vy crosses zero (linear interp), nan if none
    V = np.stack([vlat(actf(move_arm(O,(0,d))))[:,1] for d in grid],1)  # [n, grid]
    out = np.full(len(O), np.nan)
    for n in range(len(O)):
        v = V[n]; idx = np.where((v[:-1]>0)&(v[1:]<=0))[0]
        if len(idx):
            i = idx[0]; out[n] = grid[i] + v[i]/(v[i]-v[i+1])*(grid[i+1]-grid[i])
    return out
# late-descent states (t-8..t-5) of train episodes, original policy
Ol=[]; epl=[]
for i,t in zip(tr.ep, tr.t):
    Ol.append(otr[i,int(t)-8:int(t)-5]); epl += [i]*3
Ol=np.concatenate(Ol); epl=np.array(epl)
dy0 = settle_dy(act, Ol)
pred_g2cy = Ol[:,8] - dy0           # predicted settle g2c_y
rec = np.array([tr.g2cy[tr.ep==e].values[0] for e in epl])
ok = ~np.isnan(dy0)
print('settle predictor (orig): n=%d valid %d | pred g2c_y mean %.4f vs recorded %.4f | corr %.2f | rmse %.4f' % (len(dy0), ok.sum(), pred_g2cy[ok].mean(), rec[ok].mean(), np.corrcoef(pred_g2cy[ok], rec[ok])[0,1], np.sqrt(((pred_g2cy[ok]-rec[ok])**2).mean())))
cyl = Ol[:,1]
print('pred slope vs cube_y: %.3f (recorded regression -off_f slope 0.361)' % np.polyfit(cyl[ok], pred_g2cy[ok], 1)[0])
# hover states sensitivities
Oh = O_hover_tr; ah = act(Oh); vh = vlat(ah)
def sens_h(O, fn):
    return (vlat(act(fn(O)))-vlat(act(O))).mean(0)
def cube_and_arm(O,d):  # whole system moved +d in y (holding): cube_y, eef_y, joints; g2c unchanged
    O2 = move_arm(O,(0,d)); O2[:,8]+=d; O2[:,1]+=d; return O2
print('hover: d(vx,vy,vz) arm+cube moved +1cm y:', sens_h(Oh, lambda O: cube_and_arm(O,0.01)).round(5))
print('hover: d(vx,vy,vz) cube only +1cm y (cube_y,g2c_y):', sens_h(Oh, lambda O: (lambda Q: (Q.__setitem__((slice(None),1), Q[:,1]+0.01), Q.__setitem__((slice(None),8), Q[:,8]+0.01), Q)[2])(O.copy())).round(5))
print('hover: d(vx,vy,vz) arm only +1cm y:', sens_h(Oh, lambda O: move_arm(O,(0,0.01))).round(5))
print('descent: d(vx,vy) arm moved +1cm x:', (vlat(act(move_arm(Od,(0.01,0))))-v0)[:,:2].mean(0).round(5), ' cube moved +1cm x:', sens([0,7]).round(5))
print('off_p regression on cx: slope %.3f' % np.polyfit(tr.cx, tr.off_p, 1)[0])
```