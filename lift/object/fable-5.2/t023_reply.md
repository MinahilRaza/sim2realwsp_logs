HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height; in addition the policy's sideways alignment settles with the grip site offset toward -y from the cube by about 0.55 cm plus 0.38 times the cube's y position, which the 4.2 cm training cube tolerated but the 4.9 cm cube does not, so a finger lands on cubes lying on the +y side.

The sideways behaviour is not a slow controller, as I had guessed. The local response to the gripper-to-cube y reading is strong (44 command units per metre, and 68 per metre for a displaced hand), so the offset is an equilibrium the policy settles into: a pull toward an absolute sideways position, read from end-effector y and joint angles, competes with the pull toward the cube. It is also asymmetric: for cubes on the -y side the hand makes a fast initial move and ends within 3 mm, while for cubes on the +y side it stays 1.4-2.0 cm short. Perturbing the gripper-to-cube y reading also changes the gripper command (+16 per metre) and the descent, so rescaling that reading globally would affect more than the sideways motion. Before considering any edit here I need the collision condition stated properly. I will define a collision as the cube being displaced while the grip site is still well above grasp height, and tabulate it against the sideways offset in both environments to find the threshold for each cube size and the fraction of episodes at risk. That tells me how much a sideways correction could gain and how large it would need to be.

```python
def collision_table(o, a, ph, cl):
    rows = []
    for e in range(o.shape[0]):
        tm = int(ph[4][e]); tc = int(cl.t_close[e])
        half = np.median(o[e, 20:40, 2]) - 0.8
        top = 0.8 + 2 * half
        tm_ = min(tm, 499)
        # collision on top: cube displaced while grip site is still > 0.6 cm above the cube top surface
        coll = int((tm < 500) and (o[e, tm_, 47] > top + 0.006))
        t0 = max(tm_ - 2, 20)
        rows.append(dict(ep=e, cube_y=np.median(o[e, 20:40, 1]), cube_x=np.median(o[e, 20:40, 0]), r_y=o[e, t0, 8], r_x=o[e, t0, 7], eef_z_at_move=o[e, tm_, 47], top=top, coll=coll,
                         t_move=tm, t_close=tc, first_lift=int(cl.first_lift[e]), kind=cl.kind[e]))
    return pd.DataFrame(rows)
ct_tr = collision_table(tr['obs'], tr['actions'], ph_tr, cl_tr); ct_tg = collision_table(tg['obs'], tg['actions'], ph_tg, cl_tg)
print('collisions on top of cube: train %d/100, target %d/20' % (ct_tr.coll.sum(), ct_tg.coll.sum()))
print('\nTRAIN: fit r_y = a + b*cube_y: b=%.3f a=%.4f (resid sd %.4f)' % (*np.polyfit(ct_tr.cube_y, ct_tr.r_y, 1), np.std(ct_tr.r_y - np.polyval(np.polyfit(ct_tr.cube_y, ct_tr.r_y, 1), ct_tr.cube_y))))
print('TARGET: fit r_y = a + b*cube_y: b=%.3f a=%.4f' % tuple(np.polyfit(ct_tg.cube_y, ct_tg.r_y, 1)))
for nm, ct in [('train', ct_tr), ('target', ct_tg)]:
    print('\n%s: collision rate by sideways offset r_y bin' % nm)
    for lo, hi in [(-0.02, -0.006), (-0.006, 0.0), (0.0, 0.006), (0.006, 0.010), (0.010, 0.012), (0.012, 0.014), (0.014, 0.016), (0.016, 0.03)]:
        m = (ct.r_y >= lo) & (ct.r_y < hi)
        if m.sum():
            print('   r_y in [%+.3f, %+.3f): n=%3d collisions=%2d  fails=%d  median first lift %.0f' % (lo, hi, m.sum(), ct.coll[m].sum(), (ct.kind[m] != 'success').sum(), ct.first_lift[m][ct.first_lift[m] > 0].median() if (ct.first_lift[m] > 0).any() else -1))
print('\nTRAIN collisions:'); print(ct_tr[ct_tr.coll == 1].round(4).to_string(index=False))
print('\nTARGET collisions:'); print(ct_tg[ct_tg.coll == 1].round(4).to_string(index=False))
print('\nrange of r_y: train [%.4f, %.4f], target [%.4f, %.4f]; cube_y range train [%.3f, %.3f]' % (ct_tr.r_y.min(), ct_tr.r_y.max(), ct_tg.r_y.min(), ct_tg.r_y.max(), ct_tr.cube_y.min(), ct_tr.cube_y.max()))
# outcome after a collision
for nm, ct in [('train', ct_tr), ('target', ct_tg)]:
    c = ct[ct.coll == 1]
    print('%s after collision: %d success, %d fail; first lift steps %s' % (nm, (c.kind == 'success').sum(), (c.kind != 'success').sum(), sorted(c.first_lift.tolist())))
```