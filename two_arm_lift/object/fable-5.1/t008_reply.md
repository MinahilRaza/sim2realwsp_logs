HYPOTHESIS: the policy mostly servoes on the gripper-to-handle vectors (they explain most of the step-0 action difference), but its learned approach path, shaped for the small pot, collides with the larger pot/handle loop (handles 2.8 cm higher, 1.4 cm further out, loop ~20% larger) before the fingers can straddle the bar, and the arm then stays contact-blocked.

The substitution test shows that the g2h inputs (13-18) drive the action change at step 0, while absolute handle/pot positions matter little, so the policy is reactive to the handle offset and the failure must arise from how the resulting motion interacts physically with the bigger pot. To pin down when and where contact starts, I will compare the commanded joint delta (0.05·a) with the achieved joint change per step: in free motion the achieved fraction should be roughly constant, and it should collapse at the moment the gripper touches the pot. I will then print the gripper position relative to the handle in the pot's yaw frame (inward/along-bar/vertical) at the moment of contact for the failing episodes. If contact begins while the gripper is still well above the bar and inside it, the fix should make the approach come down from higher up / further out (e.g. amplify the vertical g2h response or add a height margin).

```python
def yaw_of_quat(q):  # q = x,y,z,w
    x,y,z,w = q
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def rel_in_handle_frame(o, robot):
    # vector from handle to eef expressed in frame: u = inward (handle->pot centre, horizontal), v = along bar, z up
    hs = slice(7,10) if robot==0 else slice(10,13); gs = slice(13,16) if robot==0 else slice(16,19)
    h = o[hs]; p = o[0:3]; g2h = o[gs]; eef = h - g2h
    u = p[:2]-h[:2]; u = u/np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    d = eef - h
    return np.array([d[:2]@u, d[:2]@v, d[2]])
k=0; s=seeds_tg[k]
q = O_tg[k,:,19:26]; dq = np.diff(q,axis=0); cmd = 0.05*A_tg[k,:-1,:7]
frac = (dq*cmd).sum(1)/((cmd**2).sum(1)+1e-9)
qtr = O_tr[s,:,19:26]; dqtr = np.diff(qtr,axis=0); cmdtr = 0.05*A_tr[s,:-1,:7]
fractr = (dqtr*cmdtr).sum(1)/((cmdtr**2).sum(1)+1e-9)
print('tracking fraction (achieved dq along commanded) robot0, target vs train, seed 0')
for t in range(0,80,4):
    print(f't={t:2d} tg {frac[t]:.2f} tr {fractr[t]:.2f} | eef rel handle (inward, along, up) tg {np.round(rel_in_handle_frame(O_tg[k,t],0),3)} tr {np.round(rel_in_handle_frame(O_tr[s,t],0),3)} | fingers tg {np.round(O_tg[k,t,65:67],3)} grip a {A_tg[k,t,7]:+.2f}')
```