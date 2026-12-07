HYPOTHESIS: The 3-step delay produces a slow limit cycle, dominated by the lateral joints (0,2,4,6). It drives a7 into runs of at least 5 "open" steps, so the cube is dropped. Velocity inputs (not acceleration) are part of that path.

The acceleration-input idea is refuted: scaling joint_acc to 0.5 or 0 raises long opening runs on recorded target holds (44 → 52 and 52), changes the gripper decision in 12% of train states (agreement 0.876), and does nothing for the loop, so I drop it. Halving the velocity inputs lowers long runs from 44 to 20, and the loop check with g_lat=0.25 stays at rho90 ≤1.000; but this is a counterfactual on recorded obs, where the oscillation is still present, and it changes all outputs through W0. I therefore treat velocity scaling as a secondary option, not as the main edit. In this table, lateral scaling alone gives train rho (reach 1.000, near 1.009, grasped 1.000 at p90), so it does not destabilise train; the in-plane scale 0.7 lowers rho90 in grasped from 1.001 to 0.988 in target and from 1.000 to 0.984 in train (both rows at acc scale 0). Before saving I will do a robustness check that is not tuned to the table: the rho90 for g_lat ∈ {0.2, 0.25, 0.3} and g_inp ∈ {1, 0.8} under varied conditions (delay 3, 4 and 5 steps; kp 25, 37.5 and 50). I will also count how strongly a3 and a1 saturate in reach at g_inp=0.8 (their pre-clip outputs are 2.27 and 1.16, so 1.82 and 0.93), which tells whether the in-plane scale would slow the approach. I choose g_lat and g_inp from that, then save and verify.

```python
def rho90(gl,gi,kp,delay,phase):
    cs=[c for c in cache if c[3]==phase]; return round(float(np.percentile([rho_full(*c[:3],gl,gi,1,1,kp,delay) for c in cs],90)),3)
rows=[]
for gl in [0.2,0.25,0.3]:
    for gi in [1.0,0.8]:
        for kp,delay in [(37.5,3),(37.5,4),(37.5,5),(25.0,3),(50.0,3),(50.0,0)]:
            rows.append((gl,gi,kp,delay)+tuple(rho90(gl,gi,kp,delay,p) for p in ['reach','near','grasped']))
R=pd.DataFrame(rows,columns=['g_lat','g_inp','kp','delay','reach','near','grasped']); print(R.to_string(index=False))
# pre-clip a1,a3 at reach states under g_inp scale (train matched)
o_=OTa[idx][:,20:80].reshape(-1,60); oo=np.asarray(policy_forward(W,o_)[-1],float)
for gi in [1.0,0.8,0.7]:
    print('g_inp',gi,'a1 pre-clip mean %.2f frac |out|>1 %.2f ; a3 %.2f frac %.2f ; a5 %.2f'%(gi*oo[:,1].mean(),(gi*np.abs(oo[:,1])>1).mean(),gi*oo[:,3].mean(),(gi*np.abs(oo[:,3])>1).mean(),gi*oo[:,5].mean()))
```