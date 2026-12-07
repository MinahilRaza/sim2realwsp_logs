HYPOTHESIS: The +1 cm x bias on the pot-position inputs makes the policy steer both grippers about 1 cm off along world x during the approach, shifting the pre-grasp pose. The policy and contacts are sensitive to this, so it closes less often or on worse grips. The 2.9 mm noise adds a smaller random component.

The held-phase comparison shows that during holding the target states themselves differ from training (mean commands on a[3] 0.69 vs 0.46, a[11] 0.24 vs -0.08). Removing the bias at the same states changes the commands only by the direct effect (≤0.09). So the important effect must be accumulated, set up during the approach. Next I will test the approach-phase prediction with matched pairs. At steps 10-45, before any grasp, I will compute the mean difference between target and training in the true gripper-to-handle vector, and separately the mean difference between target and training actions. If the bias drives the approach, the true vector's x component should drift towards about -1 cm (the eef converging on the biased target) while the observed vector converges to the training one.

```python
ts = [5,10,15,20,25,30,35,40,45]
rows=[]
for t in ts:
    dT0=[];dO0=[];dT1=[];dO1=[]
    for i,s in enumerate(seeds_tg):
        ot=tg['obs'][i]; orr=tr['obs'][s]
        # average over a 3-step window to reduce noise
        sl=slice(t-1,t+2)
        dT0.append((ot[sl,13:16]-B).mean(0)-orr[sl,13:16].mean(0)); dO0.append(ot[sl,13:16].mean(0)-orr[sl,13:16].mean(0))
        dT1.append((ot[sl,16:19]-B).mean(0)-orr[sl,16:19].mean(0)); dO1.append(ot[sl,16:19].mean(0)-orr[sl,16:19].mean(0))
    rows.append([t]+list((np.mean(dT0,0)*100).round(2))+list((np.mean(dO0,0)*100).round(2))+list((np.mean(dT1,0)*100).round(2))+list((np.mean(dO1,0)*100).round(2))+[round(float(np.mean(np.linalg.norm(dT0,axis=1))*100),2)])
print(pd.DataFrame(rows,columns=['t','T0x','T0y','T0z','O0x','O0y','O0z','T1x','T1y','T1z','O1x','O1y','O1z','|dT0|']).to_string())
```