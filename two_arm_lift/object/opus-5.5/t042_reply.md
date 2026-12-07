HYPOTHESIS: The target pot is ~20% larger: handles are 1.4 cm further out and ~1.4 cm higher relative to the pot centre (2.8 cm higher in absolute terms), and the pot sits 1.4 cm higher. The policy approaches the training absolute grasp location and jams without closing. A possibly heavier pot, together with the training hold height, also leaves the bottom only ~10-12 cm up.

Run 41 confirmed the geometry. Training grasps occur at about (0, -2..-4, -0.5) cm from the handle centre in the pot frame, while target failures park at (-5, ~0, +2) cm. Successful target episodes end with the pot centre at 0.99-1.04 m (bottom 10-15 cm up) versus a training median of 1.02 m, so some target successes are marginal (seed with 0.988 → 10.4 cm). The target centre height is lower even in absolute terms, which suggests the pot may also be heavier: the impedance controller can only add kp·0.05 = 2.5 Nm per joint beyond gravity compensation. I will check this by comparing steady-hold actions (which encode the torque the controller exerts, since torque ≈ kp·0.05·a when stationary) between training and target successes. If target hold actions on the lifting joints are larger or saturated, the load is heavier and the "how strongly it acts" / hold set-point is a second cause to address.

```python
def hold_stats(O, A, P, eps, t0=300, t1=500):
    m = P[eps, t0:t1, 3] & P[eps, t0:t1, 2] & P[eps, t0:t1, 5]  # both grasp & success
    a = A[eps, t0:t1]; o = O[eps, t0:t1]
    return a[m], o[m]
etr = np.where(S_tr)[0]; etg = np.where(S_tg)[0]
a_tr, o_tr = hold_stats(Otr, Atr, Ptr, etr); a_tg, o_tg = hold_stats(Otg, Atg, Ptg, etg)
print("n hold samples", len(a_tr), len(a_tg))
np.set_printoptions(suppress=True, linewidth=180)
print("TRAIN hold mean a  ", np.round(a_tr.mean(0),2))
print("TARGET hold mean a ", np.round(a_tg.mean(0),2))
print("TRAIN hold |a|>0.98 frac", np.round((np.abs(a_tr)>0.98).mean(0),2))
print("TARGET hold |a|>0.98 frac", np.round((np.abs(a_tg)>0.98).mean(0),2))
# joint velocities during hold
print("TRAIN |qvel| mean r0", np.round(np.abs(o_tr[:,40:47]).mean(0),3), " TARGET", np.round(np.abs(o_tg[:,40:47]).mean(0),3))
# eef z and pot z during hold
print("eef0 z hold train/target", np.median(o_tr[:,56]).round(3), np.median(o_tg[:,56]).round(3), " eef1 z", np.median(o_tr[:,106]).round(3), np.median(o_tg[:,106]).round(3))
print("pot z hold train/target", np.median(o_tr[:,2]).round(3), np.median(o_tg[:,2]).round(3))
print("handle0 z - eef0 z hold", np.median(o_tr[:,15]).round(3), np.median(o_tg[:,15]).round(3), " h1", np.median(o_tr[:,18]).round(3), np.median(o_tg[:,18]).round(3))
# per-episode final pot z for target success, matched training final pot z
print("matched train final pot z for target succ seeds", np.round(Otr[mtr[S_tg],-1,2],3))
# hold actions per matched episode: shoulder joint (index1) & elbow (index3) both robots
for e in etg:
    sel = Ptg[e,300:,5]
    print(int(sd_tg[e]), "tgt a[1,3,5,9,11,13] hold", np.round(Atg[e,300:][sel][:,[1,3,5,9,11,13]].mean(0),2) if sel.any() else None,
          " train", np.round(Atr[mtr[e],300:][Ptr[mtr[e],300:,5]][:,[1,3,5,9,11,13]].mean(0),2) if Ptr[mtr[e],300:,5].any() else None)
```