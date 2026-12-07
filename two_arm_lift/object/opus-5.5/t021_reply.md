HYPOTHESIS: The target pot's body is larger (handles +2.8 cm higher and 1.4 cm further out). Because the policy's descent runs on its usual schedule from a start that is now only 5.1 cm (not 7.9 cm) above the handle, the open fingertips reach handle-bar height before the gripper is horizontally over its grasp spot. They then rest on the handle loop (shoulder/elbow commands saturate with no motion), and the grasp never happens. Separately, the absolute hold height leaves the bottom marginal.

No joint is near its limit at the stall. Joint 1 (shoulder) is commanded at saturation (+0.05 rad) and joint 3 (elbow) at about −0.045 rad, with essentially no motion, so the arm is pressing down onto the pot. Pure translation, pure object re-labelling and relative-offset scaling all leave the relative approach path wrong in one way or another. Before choosing a mechanism I'll pin down exactly which bar the fingers grasp in training and where they land in the target. For each robot I'll compute the two finger-pad positions (grip site ± opening along the hand y-axis) in the pot frame for training states with grasp_i true. I'll do the same at the target stall points, where the fingers are presumably resting on top of a bar.

```python
def pads_potframe(O, r):
    Rh = hand_axes(O, r); hy = Rh[..., :, 1]
    site = O[..., 54+50*r:57+50*r]; op = O[..., 65+50*r:67+50*r]
    out=[]
    for f in range(2):
        pos = site + hy*op[..., f:f+1]
        rel = pos - O[..., 7+3*r:10+3*r]
        out.append(to_potframe_vec(O, r, rel))
    return np.stack(out, -2)  # (...,2,3)
for r in [0,1]:
    g = Ptr[..., 2+r]
    pads = pads_potframe(Otr, r)[g]   # (N,2,3) cm
    pads = pads*100
    # classify: straddling outer bar (out signs differ) vs side bar (lat on both sides of +-4.5)
    o1,o2 = pads[:,0,0], pads[:,1,0]; l1,l2 = pads[:,0,1], pads[:,1,1]
    outer = (np.sign(o1)!=np.sign(o2))
    sidep = (np.sign(l1-4.5)!=np.sign(l2-4.5)); siden = (np.sign(l1+4.5)!=np.sign(l2+4.5))
    print(f'robot{r} train grasp states n={len(pads)}: straddle outer bar {outer.mean():.2f}, side +4.5 {sidep.mean():.2f}, side -4.5 {siden.mean():.2f}')
    print('   pad pos median pad0', np.median(pads[:,0],0).round(1), 'pad1', np.median(pads[:,1],0).round(1), 'site', (np.median(pot_frame(Otr,r)[g],0)*100).round(1))
    # per episode first grasp
    st = pads_potframe(To[~S][:, 60], r)*100
    print('   target fail s60 pads per ep (out,lat,up):')
    for e in range(st.shape[0]): print('     ', tseeds[~S][e], st[e,0].round(1), st[e,1].round(1))
```