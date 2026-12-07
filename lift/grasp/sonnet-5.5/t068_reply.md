HYPOTHESIS: the main failure pipeline is a cube drop or miss, after which the cube lies tilted or rolled on the table. Its cube_quat x and y inputs reach −8σ to +6σ, which is far out of distribution because the normalisation std is only 0.09. The policy then freezes, with the arm still and the gripper closed, and never recovers. This is an absorbing state in 6 of 100 train episodes and 1 of 20 target episodes (ep 15).

Several train stuck episodes (8, 22, 38, 86, 89) first lifted at step 96–119 and then dropped the cube, so late drops are the main entry to the trap. Closing too high (gz < −1.5 cm) is a second route, and it is where the clean-grasp rate falls from ≥94% to 50–80%.

First I'll test the tilt-attenuation edit more carefully, with several scales. Metrics are:
- the sign-flip rate of a7 on train steps (only the sign drives the gripper);
- the arm action change on in-distribution (untilted) steps;
- the stuck-state response when I inject approach-like arm dynamics, since the arm will move once it wakes up.

```python
Otr_f = TR_O.reshape(-1,60); x_tr_f = normalize(Otr_f); tl_f = tilt_deg(Otr_f[:,3:7])
tt = np.tile(np.arange(500), 100)
a_base_f = act_x(x_tr_f)[0]
print('scale | a7 sign-flip rate (tilt<6 / 6-30 / >30 deg) | mean|d arm| (tilt<6 / 6-30 / >30)')
res_sc={}
for sc in [1.0, 0.5, 0.25, 0.0]:
    a_s = act_with_W0cols(x_tr_f,[3,4],sc)
    flip = (np.sign(a_s[:,7])!=np.sign(a_base_f[:,7]))
    da = np.abs(a_s[:,:7]-a_base_f[:,:7]).mean(1)
    m1=(tl_f<6); m2=(tl_f>=6)&(tl_f<30); m3=tl_f>=30
    print(f'{sc:4.2f} | {flip[m1].mean():.3f} / {flip[m2].mean():.3f} / {flip[m3].mean():.3f} | {da[m1].mean():.3f} / {da[m2].mean():.3f} / {da[m3].mean():.3f}')
# approach-like dynamics injected into stuck states
rng = np.random.default_rng(0)
m = (TR_O[:,40:100,9]<-0.03)&(TR_O[:,40:100,9]>-0.07)
ap_x = normalize(TR_O[:,40:100][m])             # approach states (normalized)
print('approach pool', len(ap_x))
cases = [('tg',15,325),('tr',22,413),('tr',57,348),('tr',65,346),('tr',89,409)]
for sc in [1.0,0.5,0.25,0.0]:
    outs=[]
    for nm_,e,t in cases:
        O = TG_O if nm_=='tg' else TR_O
        x = normalize(O[e,t]); X = np.tile(x,(300,1))
        pick = ap_x[rng.integers(0,len(ap_x),300)]
        X[:,31:45] = pick[:,31:45]          # approach-like joint_vel, joint_acc
        a = act_with_W0cols(X,[3,4],sc)
        outs.append(f'a7>0 frac {np.mean(a[:,7]>0):.2f} mean {a[:,7].mean():+.2f}')
    print(f'scale {sc}:', ' | '.join(outs))
del Otr_f, x_tr_f; gc.collect()
```