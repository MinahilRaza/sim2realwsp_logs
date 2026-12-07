HYPOTHESIS: the policy's saturated velocity-feedback (relay) loops on the redundant joints 0/2/4/5/6 turn into slow, large limit cycles in the half-gain target plant; a[7] is contaminated by these velocities, so the integrating gripper closes too early during descent and loosens during the hold.

Open-loop, zeroing the perceived velocities of joints 0/2/4/5/6 (edit A) makes a[7] in target ep 0 stay negative until g2c_z ≈ −0.015 and positive throughout the hold (0.48–1.0 instead of dipping to −0.5), removes the saturation of a[2] in the hold (training 40%→1%), and barely touches the descent commands of joints 1/3; in the training states the change is small (a[7] hold positive 0.80→0.85). Before saving, I check edit A systematically: for every target and training episode, the height at which a[7] first gives two consecutive close votes (original vs edit A), the share of open votes in the hold, and which inputs still drive the saturated a[4]/a[6] in the target hold (to see whether a position-type oscillation would remain). Confirmation: first close votes shift to lower heights in the target (toward the training distribution ≈ −0.017), hold-phase open votes mostly vanish, and the a[4]/a[6] saturation is explained by orientation inputs rather than velocities.

```python
def first_two_pos(a7, O, tmin=40):
    for t in range(tmin, len(a7)-1):
        if a7[t]>0 and a7[t+1]>0 and O[t,56]>0.035: return t, O[t,9]
    return -1, np.nan
print('first 2 consecutive close votes: g2cz  (train orig, train A | target orig, target A)')
res=[]
for i in range(20):
    r=[]
    for d in [tr,tg]:
        O=d['obs'][i]
        a_o=d['actions'][i][:,7]; a_A=policy_act(W,zero_v(O))[:,7]
        r+= [first_two_pos(a_o,O)[1], first_two_pos(a_A,O)[1]]
    res.append(r)
res=np.array(res); print(np.round(res,3)); print('means', np.nanmean(res,0).round(4))
# training 100 eps: distribution of first-two-pos height for orig and A
h_o=[]; h_A=[]
for i in range(100):
    O=tr['obs'][i]; h_o.append(first_two_pos(tr['actions'][i][:,7],O)[1]); h_A.append(first_two_pos(policy_act(W,zero_v(O))[:,7],O)[1])
print('train 100 eps: orig mean %.4f sd %.4f | A mean %.4f sd %.4f'%(np.nanmean(h_o),np.nanstd(h_o),np.nanmean(h_A),np.nanstd(h_A)))
# hold phase open votes per episode
for lab,d,n in [('train',tr,100),('target',tg,20)]:
    fo=[];fA=[]
    for i in range(n):
        m=d['is_success'][i]&(np.arange(500)>200)
        if m.sum()<10: continue
        O=d['obs'][i][m]; fo.append((d['actions'][i][m,7]<0).mean()); fA.append((policy_act(W,zero_v(O))[:,7]<0).mean())
    print(lab,'hold open-vote fraction: orig mean %.3f max %.3f | A mean %.3f max %.3f'%(np.mean(fo),np.max(fo),np.mean(fA),np.max(fA)))
# what drives saturated a4/a6 in target hold under A: field swap with matched train hold states (by joint_pos)
Oh=zero_v(S_tg_h[::5]); Th=zero_v(S_tr_h[::20])
base=policy_act(W,Oh)
print('target hold (A): frac|a4|>0.9 %.2f  |a6|>0.9 %.2f'%((np.abs(base[:,4])>0.9).mean(), (np.abs(base[:,6])>0.9).mean()))
for f in fields:
    Oc=Oh.copy()
    # nearest train hold state by joint_pos
    for k in range(len(Oc)):
        j=np.argmin(np.linalg.norm(Th[:,10:17]-Oh[k,10:17],axis=1)); Oc[k,OBS_FIELDS[f]]=Th[j,OBS_FIELDS[f]]
    a=policy_act(W,Oc)
    print('  swap %-20s frac|a4|>0.9 %.2f |a6|>0.9 %.2f mean|a4| %.2f mean|a6| %.2f'%(f,(np.abs(a[:,4])>0.9).mean(),(np.abs(a[:,6])>0.9).mean(),np.abs(a[:,4]).mean(),np.abs(a[:,6]).mean()))
```