HYPOTHESIS: delaying the close while the eef is still above gz = −1.5 cm, and reopening when the cube is more than 3 cm below the gripper, address most of the avoidable failures. The remaining risk of the delay is a deadlock. The arm policy reads the finger positions strongly (the stuck-state counterfactual showed arm |a| going from 0.01 with closed fingers to 0.9 with open ones). If the arm only keeps descending once the fingers start closing, holding the fingers open could freeze the descent at gz ≈ −2 cm.

I'll test this offline using the recorded high-close episodes (gz < −1.5 at close, 17 in train and several in target). For the steps just after the original close-onset I'll replace the finger inputs by the fully open values and compare the resulting arm actions with the recorded pre-close arm actions (same episode, 3 steps before the close). If the arm commands are close in direction and magnitude, the descent continues with open fingers.

```python
fo_f = None
def open_fingers(o):
    o=o.copy(); o[56]=0.0399; o[57]=-0.0399; o[58]=0.0; o[59]=0.0; return o
rows_dl=[]
for nm_,O,A,ci in (('tr',TR_O,TR_A,ci_tr),('tg',TG_O,TG_A,ci_tg)):
    for _,r in ci.iterrows():
        if not (r.gz < -1.5): continue
        e=int(r.ep); t=int(r.t_close)
        pre = A[e,t-4:t-1,:7].mean(0)                       # recorded arm action while fingers open, before close
        post_cf = np.array([act_x(normalize(open_fingers(O[e,t+k]))[None])[0][0,:7] for k in range(0,6)]).mean(0)   # open-finger counterfactual after onset
        post_rec = A[e,t:t+6,:7].mean(0)
        cos = lambda a,b: float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
        rows_dl.append((nm_,e,round(r.gz,1),round(np.linalg.norm(pre),2),round(np.linalg.norm(post_cf),2),round(np.linalg.norm(post_rec),2),round(cos(pre,post_cf),2),round(cos(pre,post_rec),2)))
dl=pd.DataFrame(rows_dl,columns=['env','ep','gz_close','|pre|','|post open-cf|','|post recorded|','cos(pre,open-cf)','cos(pre,recorded)'])
print(dl.to_string())
print(dl[['|pre|','|post open-cf|','|post recorded|','cos(pre,open-cf)','cos(pre,recorded)']].mean().round(2).to_string())
# descent speed pre-close in these episodes: gz change per step over the 5 steps before close
sp=[]
for nm_,O,ci in (('tr',TR_O,ci_tr),('tg',TG_O,ci_tg)):
    for _,r in ci.iterrows():
        if r.gz<-1.5:
            e=int(r.ep); t=int(r.t_close); sp.append((O[e,t,9]-O[e,t-6,9])*100/6)
print('gz rise per step in 6 steps before close (cm/step), high closes: mean %.2f min %.2f'%(np.mean(sp),np.min(sp)))
```