HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally (its lateral aim is pulled towards a preferred hand position), so far-side cubes are met with a finger on or beside them; the heavy cube is then not pushed into the centre of the hand and the policy, which withholds its lift while it reads a lateral offset with asymmetric fingers, stalls or jams; pinches in x and sag under the extra load add further losses.

The forward direction turns out not to be editable in the same safe way. In the hold, a wrong forward reading produces a persistent forward and downward drive (a 12 mm shift gives -0.48 mm per step forward and -0.25 mm per step vertical, enough to sink the hold by several millimetres), the hold has no restoring force along x (the forward drive grows with displacement, +0.075 mm per step per mm), and in the late approach the forward motion barely responds to the g2c x reading (+0.03 mm per step for 6 mm), so there is no clean servo to recalibrate. I will therefore leave x alone and accept that pinch-type drops remain. That leaves three edits: the selective lateral correction, the payload compensation, and possibly the lift decision itself, since the stall of episode 6 arises because the lift is withheld when a lateral offset is read. I will now test that third idea: for the units that carry the effect of the g2c y reading on the lift command, reduce how strongly they read g2c y, and check the stall states (lift should return), the closing phase of normal grasps (the lift must not start earlier, before the fingers have closed), and hold states (unchanged).

```python
# units carrying the g2c-y -> lift (a1) effect at grasp states; fixed rule: share of the lift effect above 2% and lateral share small
lift_units = np.where((np.abs(lift_share) > 0.02) & (np.abs(lat_share) < 0.012))[0]
print('lift-suppression units (|lift share|>0.02, |lateral share|<0.012): n=%d, net lift share %.3f, sum |lift share| %.3f, lateral share %.3f, approach a7 share %.3f' % (len(lift_units), lift_share[lift_units].sum(), np.abs(lift_share[lift_units]).sum(), lat_share[lift_units].sum(), a7app_share[lift_units].sum()))
print(' units:', lift_units.tolist())

def lift_read_edit(Wd, units, gamma):
    """these units read the lateral gripper-to-cube offset (obs 8) with weight (1-gamma), re-centred so that a zero offset reads as before"""
    Wn = {k: v.copy() for k, v in Wd.items()}
    Wn['W0'][units, 8] = Wd['W0'][units, 8] * (1 - gamma)
    # x8 = (gy - mu8)/sd8 ; keep the unit's input at gy = 0 unchanged: add W0[u,8]*gamma*(0 - mu8)/sd8
    Wn['b0'][units] += Wd['W0'][units, 8] * gamma * (0.0 - mu[8]) / sd[8]
    return Wn

def onset_stats(Wn):
    first = aT.groupby('ep').first(); early = 0; late = 0; d_on = []
    for e in first.index:
        t0, t1 = int(tc[e]), int(min(first.t[e] + 6, 499))
        S = To[e, t0:t1]
        ao = np.clip(act_raw(W, S), -1, 1)[:, 1]; an = np.clip(act_raw(Wn, S), -1, 1)[:, 1]
        lo = np.argmax(ao < -0.3) if (ao < -0.3).any() else 99; ln = np.argmax(an < -0.3) if (an < -0.3).any() else 99
        d_on.append(ln - lo)
    d_on = np.array(d_on)
    return (d_on <= -2).sum(), (d_on >= 2).sum(), d_on.mean()

# jam states: target ep 16 (finger on tilted cube) steps 100-300, target ep 18 steps 100-330
J16 = Go[16, 100:300:3]; J18 = Go[18, 100:330:3]
# closing-phase states where one finger has reached the cube but the grasp is not complete: opening still shrinking, cube on table
def closing_states(O, tcs):
    S = []
    for e in range(O.shape[0]):
        t0 = int(tcs[e])
        seg = O[e, t0:t0 + 6]
        S.append(seg[(seg[:, 56] - seg[:, 57]) > 0.058])
    return np.concatenate(S)
CS = closing_states(To, tc)
print('closing-phase states (fingers still closing, opening > 58 mm): n', len(CS))
print('\n gamma | ep6 stall a1 (a7) | closing-phase a1 | pre-lift a1 all / far | lift onset earlier>=2 / later>=2 / mean shift | steady hold d a1 d a7pos | jam16 a1 | jam18 a1 | approach lateral drive change')
v0_app = lat_drive(W, SA[:250])[0].mean()
for gamma in [0.0, 0.5, 0.75, 1.0]:
    Wn = lift_read_edit(W, lift_units, gamma)
    a6 = np.clip(act_raw(Wn, S6), -1, 1).mean(axis=0)
    acs = np.clip(act_raw(Wn, CS), -1, 1)[:, 1].mean()
    apl = np.clip(act_raw(Wn, PL), -1, 1)
    e2, l2, ms = onset_stats(Wn)
    ah = np.clip(act_raw(Wn, HT), -1, 1)
    j16 = np.clip(act_raw(Wn, J16), -1, 1)[:, 1].mean(); j18 = np.clip(act_raw(Wn, J18), -1, 1)[:, 1].mean()
    print(f' {gamma:.2f} | {a6[1]:+.3f} ({a6[7]:+.2f}) | {acs:+.3f} | {apl[:,1].mean():+.3f} / {apl[farm,1].mean():+.3f} | {e2} / {l2} / {ms:+.2f} | {(ah-aO_hold)[:,1].mean():+.4f} {(ah[:,7]>0).mean():.3f} | {j16:+.3f} | {j18:+.3f} | {lat_drive(Wn, SA[:250])[0].mean()-v0_app:+.3f}')
```