HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

This settles the depth question in favour of keeping d0 = 0.014. In the ten target successes the two-pad grasp formed 2.3–3.1 cm below the top and the hand reached a maximum of 2.4–3.4 cm before lifting, with six of the ten at 3.1 cm or deeper. So operating at the palm limit is the normal successful mode with the short carton, and it is where the interlock sends the closure. The training statistics do show lower success for very deep grasps (50–55% beyond 3.2–3.3 cm), but those are cases with the site 4–7 cm below the tall top and a tilted carton, meaning the carton had already been knocked aside, so they do not speak to a hand resting on an upright carton.

Two target failures (seeds 25 and 15) did lift the carton and still failed, so I want to see how far each failure got and whether the first shallow touch plausibly caused the later loss. I will print the first step of each phase for all 20 target episodes, and for seeds 25 and 15 the carton tilt, grasp half-gap and carton height through the hold. If those failures trace back to a shallow or skewed first contact, the interlock addresses them too; if they fail for an unrelated reason, I should lower my expected success rate.

```python
lab=pd.read_csv('/data/rollout_labels.csv'); print(lab.columns.tolist())
lt=lab[lab['file'].astype(str).str.contains('target')].copy()
print(lt.to_string())
for sd_ in (25,15):
    e=[i for i in range(20) if int(tg['seed'][i])==sd_][0]; o=tg['obs'][e].astype(np.float64); ph=tg['phases'][e]; fm=first_move(tg,e)
    top0=Z_FLOOR+TOP_RATIO*(o[5,9]-Z_FLOOR); f=0.5*(o[:,60]-o[:,61])*1000; tilt=quat_tilt(o[:,10:14])
    print('seed %d (fm=%d): step | site depth vs initial top | carton rise cm | carton tilt deg | half-gap | grasp lift carry place | carton xy'%(sd_,fm))
    for t in list(range(fm-2,fm+30,2))+list(range(fm+30,min(fm+200,500),12)):
        print('   %3d | %6.2f | %6.2f | %5.1f | %5.1f | %d %d %d %d | %.3f %.3f | eef-carton dist %.3f'%(t,(top0-o[t,51])*100,(o[t,9]-o[5,9])*100,tilt[t],f[t],ph[t-1,1],ph[t-1,2],ph[t-1,3],ph[t-1,4],o[t,7],o[t,8],np.linalg.norm(o[t,49:52]-o[t,7:10])))
```