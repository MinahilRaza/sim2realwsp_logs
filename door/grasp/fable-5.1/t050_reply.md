HYPOTHESIS: the gripper has an integrated internal target (sign(a7) moves it), and in the target the policy's a7 dithers such that the fingers stay fully open and never hook the handle; whether this is cause or symptom of the environment change is still open.

In the target there are 1615 steps where the policy commands close (a7>0.5) while the fingers are fully open, with zero finger motion, versus 277 in training; consistent with robosuite's gripper controller integrating sign(a7) into an internal target (my memory of robosuite, to be checked against the data): after a long "open" streak the internal target saturates and single close commands do nothing. I'll print the a7 and finger-position time series for ep 1 in both environments in the pull phase, and quantify how the finger velocity depends on the recent history of sign(a7) in both environments, to determine whether the gripper mechanism is identical and whether the policy's command pattern differs.

```python
i=1
print("ep1 pull phase: t | train a7 g | target a7 g")
for t in range(150,260,4):
    print(f"{t:3d} | {A_tr[i,t,7]:+.2f} {O_tr[i,t,60]:.4f} | {A_tg[i,t,7]:+.2f} {O_tg[i,t,60]:.4f}")
# Response model: dg vs cumulative sign history (last k steps)
for O,A,lab_ in [(tr['obs'],tr['actions'],'train'),(tg['obs'],tg['actions'],'target')]:
    s=np.sign(A[:,:,7]); g=O[:,:,60]
    cum=np.cumsum(s,axis=1)
    # look at steps where g in mid-range (0.01-0.03), regress dg on sign(a7) current and previous
    dg=g[:,1:]-g[:,:-1]
    mid=(g[:,:-1]>0.01)&(g[:,:-1]<0.03)
    for k in [0,1,2,3]:
        sk=np.roll(s,k,axis=1)[:,:-1]
        print(lab_, f"lag {k}: mean dg when sign=+1: {dg[mid&(sk>0)].mean():+.5f}, sign=-1: {dg[mid&(sk<0)].mean():+.5f}")
```