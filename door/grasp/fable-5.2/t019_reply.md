HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy begins opening only as the fingertips arrive at the handle, and when finger 0 lands on the handle face before it is open far enough (about 0.035 m) the weak actuator cannot slide it outward under the arm's forward push, so the handle never enters the gripper; a looser hold during the pull is a secondary effect.

The gripper command is a distributed readout: no hidden unit has a weight above 0.1 on a[7], and the five largest contributors explain only 20% of the drop in a[7] during the approach, so there is no single trigger unit to rescale. The mean a[7] falls gradually from about +0.5 at t=20 to about -0.4 at t=38, and the weak fingers move at most 2.5 mm per step, so for finger 0 to be at 0.036 m when the advance begins (about t=43 in episode 5), opening must begin by about t=27 and proceed without reversals; the policy currently starts at t=30-31 and wastes steps. That means I need a[7] shifted negative by roughly 0.3-0.5 specifically during the approach, not during the reach before it or the hold afterwards. To do this with the network's own representation I will survey the last hidden layer for units that code approach progress: for each unit, its mean activation as a function of distance to the handle during the approach, where it switches, how consistent that is across episodes, and what it does in the turn and hold phases. Units that switch at about 0.09-0.11 m could carry an earlier trigger.

```python
# full hidden activations for train (100 eps x 500) and target
def all_h(O):
    E = O.shape[0]
    h0 = np.zeros((E,500,256),dtype=np.float32); h1 = np.zeros((E,500,256),dtype=np.float32); out = np.zeros((E,500,8),dtype=np.float32)
    for e in range(E):
        a,b,c = fwd(W, O[e]); h0[e]=a; h1[e]=b; out[e]=c
    return h0,h1,out
h0_tr,h1_tr,out_tr = all_h(To); h0_tg,h1_tg,out_tg = all_h(Go)
d_tr = np.linalg.norm(To[:,:,10:13],axis=2); d_tg = np.linalg.norm(Go[:,:,10:13],axis=2)
tt = np.arange(500)[None,:].repeat(100,0)
# phase masks (train)
pre = (tt<70)&(To[:,:,13]<0.05)                      # before handle turn
bins = [(0.30,0.20),(0.20,0.15),(0.15,0.12),(0.12,0.10),(0.10,0.085),(0.085,0.07),(0.07,0.055),(0.055,0.045)]
first_pass = np.zeros_like(pre)
for e in range(100):
    tmin = np.argmax(d_tr[e]<0.045) if (d_tr[e]<0.045).any() else 60
    first_pass[e,:tmin+1] = True
prof = np.zeros((len(bins),256)); prof_sd = np.zeros((len(bins),256)); nb=[]
for k,(hi,lo) in enumerate(bins):
    m = pre&first_pass&(d_tr<hi)&(d_tr>=lo)
    prof[k] = h1_tr[m].mean(0); prof_sd[k] = h1_tr[m].std(0); nb.append(int(m.sum()))
print('samples per distance bin', nb)
turn = (To[:,:,13]>0.3)&(To[:,:,13]<1.3)
hold = (To[:,:,6]>0.3)&(tt>250)
pull = (To[:,:,13]>1.5)&(To[:,:,6]>0.05)&(To[:,:,6]<0.3)
m_turn = h1_tr[turn].mean(0); m_hold = h1_tr[hold].mean(0); m_pull = h1_tr[pull].mean(0)
# candidate early-switch units: far (d>0.15) vs near (0.085-0.10) differ by >1.2 and low within-bin sd
swing = prof[4]-prof[1]
cand = np.argsort(-np.abs(swing))[:25]
print('unit | h1 by distance bin (0.30-0.20, .20-.15, .15-.12, .12-.10, .10-.085, .085-.07, .07-.055, .055-.045) | turn pull hold | sd@.12-.10 | W2[7] | max|W2 arm|')
for j in cand:
    print(f'{j:4d} | '+' '.join(f'{v:+.2f}' for v in prof[:,j])+f' | {m_turn[j]:+.2f} {m_pull[j]:+.2f} {m_hold[j]:+.2f} | {prof_sd[3,j]:.2f} | {W["W2"][7,j]:+.3f} | {np.abs(W["W2"][:7,j]).max():.3f}')
```