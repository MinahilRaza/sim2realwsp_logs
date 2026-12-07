HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. The approach brings the open fingers down onto the raised rim about 4-6 cm inside the bar, where they rest at about +2 cm above bar height. The policy keeps pressing down, friction against the heavy, unmoving pot blocks the outward slide, and the gripper stays parked for the rest of the episode.

The failure trajectories show a clear, repeated stall pattern. In seeds 0, 3, 7, 9 and 10, one or both grippers park fully open at about (-4 to -6 cm out, small side offset, +1.7 to +2.6 cm up) from step ~20 until the end, and the pot does not move at all. That looks like a finger sitting on the rim top, not free-space hovering. In training the same situation resolves because the lighter pot slides. If this is right, the fix should stop the downward push in that situation, and perhaps strengthen the outward motion, so the gripper can slide off the rim toward the bar. To test it, I'll compute the policy's commanded Cartesian motion (pot frame: out, side, up) at these stalled target states. I'll compare it with the commands in training states at the same relative position during a normal approach. The hypothesis predicts a strong downward command with only a modest outward component at the stall states; a command that is already mostly outward or upward would refute it.

```python
def cart_cmd(O, r):
    q = O[:, cs[r][0]]; J = jac6(q, r)
    a_ = np.clip(np.asarray(policy_act(Wo, O)), -1, 1)[:, 8*r:8*r+7]
    v = np.einsum('nij,nj->ni', J[:, :3], 0.05*a_)          # m per step (commanded)
    ax_ = potaxes(O, r)                                     # rows out, side, up
    return np.einsum('naj,nj->na', ax_, v)
def stall_sel(Oarr, r, tmin, tmax):
    pts = []
    for e in range(len(Oarr)):
        R_ = potframe(Oarr[e], r); g_ = Oarr[e, :, sl('robot%d_gripper_qpos'%r)][:, 0]
        vel = np.linalg.norm(np.diff(Oarr[e, :, cs[r][3]], axis=0), axis=1)
        for t in range(tmin, tmax):
            if g_[t] > 0.035 and -0.07 < R_[t,0] < -0.03 and 0.01 < R_[t,2] < 0.03 and abs(R_[t,1]) < 0.05:
                pts.append((e, t, vel[t] if t < len(vel) else np.nan))
    return pts
for r in (0,1):
    st_tg = [p for p in stall_sel(Otg, r, 60, 499) if p[2] < 0.002]
    st_tr = stall_sel(Otr, r, 5, 60)
    Os_tg = np.stack([Otg[e, t] for e, t, _ in st_tg]) if st_tg else None
    Os_tr = np.stack([Otr[e, t] for e, t, _ in st_tr])
    for nm_, Os_ in [('TG stall', Os_tg), ('TR approach same rel pos', Os_tr)]:
        if Os_ is None: print(nm_, 'none'); continue
        v_ = cart_cmd(Os_, r)*1000; R_ = potframe(Os_, r)*100
        a_ = np.clip(np.asarray(policy_act(Wo, Os_)), -1, 1)[:, 8*r:8*r+8]
        print(f"r{r} {nm_:26s} n={len(Os_):4d} relpos med {np.round(np.median(R_,0),1)} cmd mm/step out {np.median(v_[:,0]):5.2f} side {np.median(v_[:,1]):5.2f} up {np.median(v_[:,2]):5.2f} | a j1..j7 {np.round(np.median(a_[:, :7],0),2)} grip {np.median(a_[:,7]):.2f}")
```