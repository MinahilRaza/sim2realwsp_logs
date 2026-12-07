HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The yaw sweep rules out the quaternion reading: the sideways command persists for every yaw. Replacing input groups shows it comes mainly from the joint velocity and acceleration readings being zero in a stalled arm; with the velocities of a moving arm the command drops from about -2.7 to -0.6 mm/step. So this is the policy's own velocity feedback kicking a stationary arm into motion, not an artefact of the tilt edit. The tipped-cube states go from a certain dead end to motion with an unknown outcome, which cannot make those episodes worse.

The larger remaining risk for the score is the hold droop: target ep1 and ep2 end at 43 and 44 mm against a 40 mm threshold, so 2 of 20 recorded successes had under 4 mm of margin. I want to re-examine how the margin is lost over time: hand sag, the cube sliding in the fingers, or the policy lowering the hand in response. For every target episode I will print end-of-episode hand height, cube height, cube offset in the hand and tilt, with the training twin alongside, plus the vertical drive under original and edited weights early and late in the hold. If the loss is mostly in-hand slip that the policy does not counteract, I need to check how the edited policy responds to slip. If it is hand sag, the load feed-forward already addresses it.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
def drive(W, o):
    a = policy_act(W, o); J = jac(o[:, 10:17])
    return np.einsum('nj,nj->n', J[:, 2, :], a[:, :7])
def summ(o, sl):
    oo = o[sl]
    return (1000*(oo[:, 47].mean()-0.8), 1000*(oo[:, 2].mean()-0.8), 1000*oo[:, 9].mean(), tilt_deg(oo).mean(), 1000*(oo[:, 56]-oo[:, 57]).mean())
print('per target episode (lifted holds only). columns: early = first 40 lifted steps after t>=130, late = last 40 steps')
print(' ep | TARGET hand z early->late | cube z early->late | g2c_z early->late | tilt early->late | opening | drive orig early/late -> edit early/late || TRAIN twin hand z, cube z, g2c_z, tilt (late)')
rows = []
for e in range(20):
    o = otg[e]; cz = o[:, 2] - 0.8
    if not (cz[-40:] > 0.03).all() or not (cz[130:170] > 0.03).all():
        print(f' {e:2d} | not a continuous hold (cube z at 150: {1000*cz[150]:.0f}, at end {1000*cz[-1]:.0f} mm)'); continue
    se, sl_ = slice(130, 170), slice(460, 500)
    he, ce, ge, te, ope = summ(o, se); hl, cl, gl, tl_, opl = summ(o, sl_)
    d0e, d0l = drive(orig, o[se]).mean(), drive(orig, o[sl_]).mean(); d1e, d1l = drive(ed, o[se]).mean(), drive(ed, o[sl_]).mean()
    ot = otr[e]; ht, ct, gt, tt_, _ = summ(ot, sl_)
    rows.append((e, he, hl, ce, cl, ge, gl, te, tl_, d0l, d1l, ht, ct, gt, tt_))
    print(f' {e:2d} | hand {he:5.1f}->{hl:5.1f} | cube {ce:5.1f}->{cl:5.1f} | g2c_z {ge:+5.1f}->{gl:+5.1f} | tilt {te:4.1f}->{tl_:4.1f} | open {opl:4.1f} | drive {d0e:+.3f}/{d0l:+.3f} -> {d1e:+.3f}/{d1l:+.3f} || train: hand {ht:5.1f} cube {ct:5.1f} g2c_z {gt:+5.1f} tilt {tt_:4.1f}')
R = np.array(rows)
print('\nmeans over continuous holds: target hand early->late %.1f->%.1f, cube %.1f->%.1f, g2c_z %+.1f->%+.1f, tilt %.1f->%.1f | train twin late: hand %.1f cube %.1f g2c_z %+.1f tilt %.1f' % (R[:,1].mean(), R[:,2].mean(), R[:,3].mean(), R[:,4].mean(), R[:,5].mean(), R[:,6].mean(), R[:,7].mean(), R[:,8].mean(), R[:,11].mean(), R[:,12].mean(), R[:,13].mean(), R[:,14].mean()))
print('correlation across target holds: late cube z vs late hand z %.2f | late cube z vs late g2c_z %.2f | late hand z vs late g2c_z %.2f | late hand z vs late tilt %.2f' % (np.corrcoef(R[:,4], R[:,2])[0,1], np.corrcoef(R[:,4], R[:,6])[0,1], np.corrcoef(R[:,2], R[:,6])[0,1], np.corrcoef(R[:,2], R[:,8])[0,1]))
# training set: same statistics over all continuous holds
rt = []
for e in range(100):
    o = otr[e]; cz = o[:, 2] - 0.8
    if (cz[-40:] > 0.03).all() and (cz[130:170] > 0.03).all():
        rt.append(summ(o, slice(130,170))[:4] + summ(o, slice(460,500))[:4])
rt = np.array(rt)
print('TRAIN (n=%d holds): hand early->late %.1f->%.1f | cube %.1f->%.1f | g2c_z %+.1f->%+.1f | tilt %.1f->%.1f | min late cube z %.1f mm | corr(late hand z, late g2c_z) %.2f' % (len(rt), rt[:,0].mean(), rt[:,4].mean(), rt[:,1].mean(), rt[:,5].mean(), rt[:,2].mean(), rt[:,6].mean(), rt[:,3].mean(), rt[:,7].mean(), rt[:,5].min(), np.corrcoef(rt[:,4], rt[:,6])[0,1]))
```