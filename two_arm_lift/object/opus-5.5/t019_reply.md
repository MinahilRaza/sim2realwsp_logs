HYPOTHESIS: The target pot's body is larger (handles +2.8 cm higher and 1.4 cm further out). The policy's descent is governed mostly by the gripper's height relative to the handle, so in the target its open gripper starts 2.8 cm "closer" vertically, reaches bar height while still ~4 cm inboard, and lands a finger on top of the handle bar (jam, no grasp). It also holds at the training absolute height, leaving the bottom marginal.

The model comparison refutes the pure-translation fix. Perceiving the scene and arm translated by −Δ leaves the approach essentially unchanged: height above the handle at steps 10/15/20 is 3.3/2.1/0.5 cm, versus 3.5/2.4/1.2 cm unedited and 6.2/4.9/3.5 cm in training. Because g2h is unchanged under translation, the descent is driven by the relative height. The arm then starts only 5.1 cm above the handle instead of 7.9 cm and reaches bar level about 10 steps "early" relative to its outward progress. The recorded jam point (out −4.4, up +1.9 cm) fits a finger landing on the bar if the fingers open along the outward axis. I'll check that geometry by computing the finger-slide axis (hand y-axis) and fingertip positions in the pot frame at the jam and at training grasps. If one fingertip sits right on the bar at the jam and the bar sits between the fingertips in training, the collision mechanism is confirmed.

```python
def hand_axes(O, r):
    q = O[..., 19+50*r:26+50*r]; _, Rf = fk_full(q, fkp[r]); Rh = Rf @ Roff[(r,'eef_quat')]
    return Rh  # columns: hand x,y,z in world
def to_potframe_vec(O, r, v):
    h = O[..., 7+3*r:10+3*r]; p = O[..., 0:3]
    u = h[..., :2]-p[..., :2]; u = u/np.linalg.norm(u,axis=-1,keepdims=True); w = np.stack([-u[...,1],u[...,0]],-1)
    return np.stack([(v[...,:2]*u).sum(-1),(v[...,:2]*w).sum(-1),v[...,2]],-1)
for nm, O_, eps_, s in [('train grasp s45', Ro, slice(None), 45), ('target fail s60', To[~S], slice(None), 60), ('target succ s80', To[S], slice(None), 80)]:
    for r in [0,1]:
        Rh = hand_axes(O_[:, s], r)
        ax = {k: np.median(to_potframe_vec(O_[:, s], r, Rh[..., :, i]),0).round(2) for i,k in enumerate(['hx','hy','hz'])}
        print(nm, 'robot', r, 'hand axes in pot frame (out,lat,up):', ax, ' finger opening each (cm)', (np.median(np.abs(O_[:, s, 65+50*r:67+50*r]),0)*100).round(2))
```