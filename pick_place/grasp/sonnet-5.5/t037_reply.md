HYPOTHESIS: The target gripper's command integrator ramps ~5x slower (~0.002 m/step of gap). The policy's close command at grasp and open command at release are timed for the fast ramp. In the target the fingers reach the carton ~10 steps after the lift has begun, and release it ~10 steps (~10 cm) further along the carry path than in training.

Run 36 shows the gripper pre-activation over the carry declines smoothly as the carton moves toward the target bin.
- It is ~5.3 while the carton is deep in the start bin (y ≈ -0.23).
- It is ~2.0 ten steps before the open command (carton at y ≈ -0.02, x ≈ 0.12) and crosses 0 at the open command (y ≈ 0.07).

So an offset of about -2 applied once the carton is near or over the bin divider would move the open command ~10 steps earlier. The target's ~15-step release would then free the carton about where training releases it. That is anticipation of the slower ramp with a physical basis (extra delay × hand speed). The p5 values during the held phase in the start bin (≥ 1.7-2.4) show where such an offset would and would not risk opening early.

For the grasp side I need to quantify what a positive offset does before deciding whether it is safe. The policy regulates the gap toward a set point g*, so an offset Δ lowers g*: the gripper pre-closes more and starts the final close from a narrower gap. I'll compute g* (the gap where the gripper command crosses zero) on recorded training approach states 1-20 steps before grasp onset, for Δ = 0, 0.5, 1, 1.5, 2, keyed to the carton's position below the grip site. The fingers must stay wider than the carton's diagonal (~0.062-0.066) until they are past its top (offset z < ~0.07).

```python
gap_grid=np.linspace(0.0,0.08,81)
def gstar_vec(O, delta):
    n=len(O); G=np.zeros(n)
    for i in range(n):
        Oc=np.repeat(O[i][None],len(gap_grid),0); Oc[:,60]=gap_grid/2; Oc[:,61]=-gap_grid/2; Oc[:,62:64]=0
        p=policy_forward(W,Oc)[5][:,7]+delta
        # g* = largest gap at which command is 'open' (p<0) ... regulator: close when gap > g*
        pos=p>0
        if pos.all(): G[i]=0.0
        elif (~pos).all(): G[i]=0.08
        else:
            # find highest gap where p<=0 and above which p>0
            idx=np.where(~pos)[0]; G[i]=gap_grid[idx.max()]
    return G
St=[];Z=[];Rl=[]
for k in range(100):
    g=grasp_on[k]
    if g<25: continue
    for r_ in range(-20,0):
        St.append(tr['obs'][k,g+r_]); Z.append(tr['obs'][k,g+r_+1,2]); Rl.append(r_)
St=np.array(St); Z=np.array(Z); Rl=np.array(Rl)
for delta in [0,0.5,1,1.5,2]:
    G=gstar_vec(St,delta)
    out=[]
    for lo,hi in [(0.09,0.2),(0.07,0.09),(0.055,0.07),(0.0,0.055)]:
        mm=(Z>=lo)&(Z<hi); out.append(f'z[{lo},{hi}) n={mm.sum()} g* med {np.median(G[mm]):.3f} p10 {np.percentile(G[mm],10):.3f}')
    print('delta',delta,' | '.join(out))
```