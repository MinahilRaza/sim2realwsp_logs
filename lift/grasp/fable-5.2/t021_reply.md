HYPOTHESIS: the cube is roughly three times heavier in the target environment; the dominant failure path is the policy's weak lateral alignment: it arrives with the cube up to 15 mm to one side, a finger lands on or beside the heavy cube, which is not nudged into the centre of the hand as the light cube was, and the policy then withholds its lift because the fingers are asymmetric (stall) or presses on a tilted cube (jam); off-centre pinches in x and sag under the extra load are secondary.

The last probe shows that cancelling the extra load would raise the episode 6 stall by only about 3 mm, so payload compensation alone does not rescue it. What holds the lift back there is the lateral asymmetry: with the same states but the cube centred between the fingers (g2c y set to 0) or the two fingers made symmetric, the mean lift command on joint 1 jumps from -0.06 to about -0.4. So the policy lifts decisively only when the cube sits centred in the hand, and the heavy cube stays where the fingers first met it (10 mm off-centre) instead of being pushed to the centre. All three target episodes that stalled or jammed (6, 16, 18) arrived with g2c y of +14 to +15 mm. I will now check how general this is: for every episode in both data sets, the lateral error at arrival against what followed (time to first lift, tilt, asymmetry of the fingers at grasp, final outcome). If large arrival errors lead to trouble mostly in the target and rarely in training, then speeding up the lateral alignment during the approach is the edit with the highest value, and I will study that pathway next.

```python
def episode_table(O, A, succ, P):
    rows = []
    for e in range(O.shape[0]):
        z = O[e, :, 2]
        t_arr = int(P.t[e])
        lifted = np.where(z > 0.84)[0]
        t_lift = int(lifted[0]) if len(lifted) else -1
        # finger asymmetry and gy 12 steps after arrival
        tt = min(t_arr + 14, 499)
        o = O[e, tt]
        tilt_peak = tilt_deg(O[e, t_arr:t_arr + 40, 3:7]).max()
        rows.append(dict(ep=e, t_arr=t_arr, gy_arr=P.gy[e] * 1000, gx_arr=P.gx[e] * 1000, ext=P.ext[e] * 1000,
                         clear=(P.opening[e] / 2 - abs(P.gy[e]) - P.ext[e]) * 1000, gy_14=o[8] * 1000, asym_14=(o[56] + o[57]) * 1000,
                         tilt_peak40=tilt_peak, t_lift=t_lift, delay=(t_lift - t_arr) if t_lift >= 0 else 999, frac_lifted=(z > 0.84).mean(), success=int(succ[e])))
    return pd.DataFrame(rows)

eT = episode_table(To, Ta, tr['success'], pT)
eG = episode_table(Go, Ga, tg['success'], pG)
pd.set_option('display.width', 250)
print('TARGET episodes sorted by lateral error at arrival (mm):')
print(eG.sort_values('gy_arr').round(1).to_string(index=False))
print('\nTRAIN, same 20 initial states:')
print(eT.iloc[:20].sort_values('gy_arr').round(1).to_string(index=False))

print('\nTRAIN 100 episodes by |gy| at arrival:')
for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 20)]:
    m = (eT.gy_arr.abs() >= lo) & (eT.gy_arr.abs() < hi)
    print(f' |gy_arr| in [{lo:2d},{hi:2d}) mm: n={m.sum():3d} success {eT[m].success.mean():.2f} median delay arrival->lift {eT[m].delay.median():5.1f} mean tilt peak {eT[m].tilt_peak40.mean():5.1f} frac lifted {eT[m].frac_lifted.mean():.2f}')
print('TARGET 20 episodes by |gy| at arrival:')
for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 20)]:
    m = (eG.gy_arr.abs() >= lo) & (eG.gy_arr.abs() < hi)
    if m.sum():
        print(f' |gy_arr| in [{lo:2d},{hi:2d}) mm: n={m.sum():3d} success {eG[m].success.mean():.2f} median delay arrival->lift {eG[m].delay.median():5.1f} mean tilt peak {eG[m].tilt_peak40.mean():5.1f} frac lifted {eG[m].frac_lifted.mean():.2f}')
```