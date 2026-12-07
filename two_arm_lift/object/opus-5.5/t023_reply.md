HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; handle-to-rim geometry unchanged). The policy's descent from the fixed home pose runs on its training schedule, so in target the inboard fingertip passes the rim zone about 2 cm lower (median inner-pad height over the rim zone 2.0/2.3 cm vs 4.4/5.7 cm in training), lands on the rim, and the grasp fails. Separately, the absolute hold height leaves the bottom marginal.

The rim-crossing statistic separates the groups: target failures pass with the inboard pad 1.3–2.5 cm above the handle bar (the rim top is at +1 cm), target successes at ~2.7–3.4 cm, training at ~4.4–5.7 cm. Pure translation cannot fix this, because the relative start (5.1 cm instead of 7.9 cm above the handle) is what differs. The fix must make the arm descend less, or later, relative to its outward progress when the pot is taller. To find which network pathway controls the descent, I'll measure on training approach states (steps 5–25) the finite-difference sensitivity of commanded Cartesian motion (out, lat, up) to +1 cm in each separate input: relative g2h z, absolute handle z, pot z, own eef_pos z, own joints (z-equivalent), relative g2h outward, and absolute handle outward. A large positive up-response to handle/pot height would make that pathway the natural lever.

```python
def potframe_cmd(O, act, r):
    c = cmdcart(O, act, r)
    return to_potframe_vec(O, r, c)
Os = Ro[:, 5:26].reshape(-1,119); a0_ = policy_act(Wo, Os)
def unit_out(O, r):
    h = O[..., 7+3*r:10+3*r]; p = O[..., 0:3]; u = h[..., :2]-p[..., :2]; u = u/np.linalg.norm(u,axis=-1,keepdims=True)
    return np.concatenate([u, np.zeros(u.shape[:-1]+(1,))],-1)
for r in [0,1]:
    base = potframe_cmd(Os, a0_, r)
    ez = np.array([0,0,0.01]); uo = unit_out(Os, r)*0.01
    tests = {}
    O1=Os.copy(); O1[:, 13+3*r+2] += 0.01; tests['g2h_z only (+1cm: handle higher rel)']=O1
    O1=Os.copy(); O1[:, 7+3*r+2] += 0.01; tests['handle_z abs only']=O1
    O1=Os.copy(); O1[:, 2] += 0.01; tests['pot_z abs only']=O1
    O1=Os.copy(); O1[:, 54+50*r+2] += 0.01; tests['eef_z abs only']=O1
    tests['joints (+1cm z)'] = shift_robot(Os, r, ez)
    O1=Os.copy(); O1[:, 13+3*r:15+3*r] += uo[:, :2]; tests['g2h_out only (+1cm handle further out)']=O1
    O1=Os.copy(); O1[:, 7+3*r:9+3*r] += uo[:, :2]; tests['handle_out abs only']=O1
    O1=Os.copy(); O1[:, 7+3*r:9+3*r] += uo[:, :2]; O1[:, 13+3*r:15+3*r] += uo[:, :2]; tests['handle_out abs+g2h']=O1
    print(f'robot{r}: base cmd (out,lat,up) mm', (base.mean(0)*1000).round(1))
    for k, Oc in tests.items():
        d = potframe_cmd(Oc, policy_act(Wo, Oc), r) - base
        print(f'   {k:40s} d cmd (out,lat,up) mm', (d.mean(0)*1000).round(2))
```