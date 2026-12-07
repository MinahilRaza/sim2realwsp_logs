HYPOTHESIS: The target pot is larger, so handles and rim are 2.8 cm higher and 1.4 cm further out. The grippers settle about 2 cm above and about 4 cm inboard of the handle bar, likely sitting on the handle/rim. The policy never sends the close command there (a7/a15 stay at −0.5…−1 instead of going to +1 near step 40 as in training).

The traces show that in failed target episodes the pot is never touched. The arms stall with g2h ≈ (−1, −4…−5, −2) cm for robot0, and since g2h = handle − eef, the grip site is above and inboard of the handle. The gripper command stays open the whole episode, while in training it switches to +1 around step 35–45 once the gripper is at the handle. Next I'll separate two explanations for the stall. One is that the policy has reached its own fixed point: small actions while stationary. The other is that the arm is physically blocked: actions keep commanding motion but the joints don't move. To check, I'll express the grip-site offset in the pot's own frame (outward handle axis, lateral, vertical) and compare action magnitudes and joint speeds during the stall with training.

```python
def pot_frame(O, r):
    # handle axis: outward from pot centre to handle r, horizontal
    h = O[..., 7+3*r:10+3*r]; p = O[..., 0:3]
    u = h[..., :2]-p[..., :2]; u = u/np.linalg.norm(u,axis=-1,keepdims=True)
    v = np.stack([-u[...,1], u[...,0]],-1)
    g = O[..., 13+3*r:16+3*r]   # handle - eef
    rel = -g  # eef - handle
    return np.stack([(rel[...,:2]*u).sum(-1), (rel[...,:2]*v).sum(-1), rel[...,2]],-1)  # out, lateral, up
for r in [0,1]:
    pt = pot_frame(To, r); pr = pot_frame(Ro, r)
    print(f'robot{r}: eef - handle in pot frame (out, lat, up) cm, median; train vs target success vs target failure')
    S = tg['success']
    for s in [20,30,40,50,80,150]:
        print(s, (np.median(pr[:,s],0)*100).round(1), (np.median(pt[S,s],0)*100).round(1), (np.median(pt[~S,s],0)*100).round(1))
# stall analysis: joint speed and action magnitude for robot0 arm in target failures, steps 40-100
S = tg['success']
jv0 = np.abs(To[:,40:100,40:47]).mean((1,2)); a0 = np.abs(Ta[:,40:100,0:7]).mean((1,2))
jv0r = np.abs(Ro[:,40:100,40:47]).mean((1,2)); a0r = np.abs(Ra[:,40:100,0:7]).mean((1,2))
print('target fail jointvel', jv0[~S].round(3), 'act', a0[~S].round(3))
print('target succ jointvel', jv0[S].round(3), 'act', a0[S].round(3))
print('train jointvel', jv0r.round(3), 'act', a0r.round(3))
```