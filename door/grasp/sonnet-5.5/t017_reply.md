HYPOTHESIS: the slip is caused by the policy's own gripper command. In the early pull (handle at its stop, hinge 0.13–0.2) target a7 hovers around zero with a negative drift, so finger 1 opens steadily (q1 rises at about 0.002 per step) until it reaches its limit. The hand drifts off the handle, whereas in training a7 is mostly positive in this window. The reason is that the inputs the policy reads (finger positions and hand–handle offsets) lie slightly outside what it saw in training, because the fingers close about 9% less per command.

Next I'll find which inputs and hidden units drive that shift in a7. First I'll verify that policy_act reproduces the recorded actions, then I'll use counterfactual forward passes in the early-pull window. I will swap each observation group for its training counterpart (phase-aligned) and see how much of the a7 gap that explains.

```python
W0=load('W0');b0=load('b0');W1=load('W1');b1=load('b1');W2=load('W2');b2=load('b2')
Wd={n:load(n) for n in NAMES}
x_,p0,h0_,p1,h1_,out_=policy_forward(Wd,O_tg[3,:50])
print("fwd check vs recorded (target ep3, first 50):", np.abs(out_-A_tg[3,:50]).max(), np.abs(np.clip(out_,-1,1)-A_tg[3,:50]).max())
print(type(NORM), list(NORM.keys()) if isinstance(NORM,dict) else NORM)
# early-pull windows aligned at handle>1.5
def windows(O,S,lo=-10,hi=40):
    idx=[]
    for i in range(O.shape[0]):
        if S[i,1]>=0 and S[i,1]+hi<500: idx.append((i,S[i,1]+lo,S[i,1]+hi))
    return idx
win_tr=[w for w in windows(O_tr,S_tr) if True]; win_tg=windows(O_tg,S_tg)
def collect(O,A,win):
    return np.concatenate([O[i,a:b] for i,a,b in win]), np.concatenate([A[i,a:b] for i,a,b in win])
Ow_tr,Aw_tr=collect(O_tr,A_tr,win_tr); Ow_tg,Aw_tg=collect(O_tg,A_tg,win_tg)
print("window sizes",len(Ow_tr),len(Ow_tg))
print("a7 mean in window: train %.3f target %.3f ; frac>0: %.2f %.2f"%(Aw_tr[:,7].mean(),Aw_tg[:,7].mean(),(Aw_tr[:,7]>0).mean(),(Aw_tg[:,7]>0).mean()))
# by-offset a7 mean (aligned at handle>1.5)
for k,(lo,hi) in enumerate([(-10,0),(0,10),(10,20),(20,30),(30,40)]):
    a_tr=np.mean([A_tr[i,S_tr[i,1]+lo:S_tr[i,1]+hi,7].mean() for i in range(100) if S_tr[i,1]>=0 and S_tr[i,1]+hi<500])
    a_tg=np.mean([A_tg[i,S_tg[i,1]+lo:S_tg[i,1]+hi,7].mean() for i in range(20) if S_tg[i,1]>=0 and S_tg[i,1]+hi<500])
    print(f"offset {lo:+d}..{hi:+d}: a7 train {a_tr:+.3f} target {a_tg:+.3f}")
# per-field mean diff in window (target - train)
rows=[]
for k,s in OBS_FIELDS.items():
    dm=Ow_tg[:,s].mean(0)-Ow_tr[:,s].mean(0); sd=Ow_tr[:,s].std(0)+1e-9
    rows.append((k,np.abs(dm/sd).max(),np.argmax(np.abs(dm/sd)),dm[np.argmax(np.abs(dm/sd))]))
print(pd.DataFrame(rows,columns=['field','max |dmean|/std','dim','dmean']).round(4).to_string())
```