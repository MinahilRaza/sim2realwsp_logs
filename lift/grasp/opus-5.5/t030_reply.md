HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube, so marginal lifts stall and holds sag. Heavy cubes also rotate out of off-centre grasps more often, which exposes a fragile recovery (ep 15: after the drop a7 stays slightly positive and the empty gripper never reopens, whereas the training twin reopened ~20 steps after its drop).

Ep 15's failure has two parts: the heavy cube rotating out during lift (physics), then a deadlock where the policy hovers with a closed, empty gripper. The deadlock is a generic weakness of the policy that the heavier cube triggers more often. It is not something the payload change itself requires. The core, cause-level correction is to let the policy anticipate the heavier payload whenever it is carrying the cube. I will build Fix A now: a feed-forward on the arm joints equal to the extra sustained action the target payload demands, gated by the policy's own "gripper closed" unit 191. First I compute the feed-forward vector robustly as the per-joint median over matched, normally-held episode pairs of (target − training) hold actions. As a cross-check I compare it with (2.93 − 1) × the training hold action predicted by the mass ratio. Close agreement between the two estimates would support using the measured vector.

```python
good=[i for i in range(20) if i not in (0,6,8,15,16,18)]
D=[];TR=[]
for i in good:
    m1=Otr[i,200:,2]>0.845; m2=Otg[i,200:,2]>0.845
    D.append(Atg[i,200:,:7][m2].mean(0)-Atr[i,200:,:7][m1].mean(0)); TR.append(Atr[i,200:,:7][m1].mean(0))
D=np.array(D); TR=np.array(TR)
dff_med=np.median(D,0); dff_mean=D.mean(0)
print('n pairs',len(good))
print('median diff', dff_med.round(4)); print('mean diff  ', dff_mean.round(4), '\nse', (D.std(0)/np.sqrt(len(D))).round(4))
print('1.93 x train hold action', (1.93*np.median(TR,0)).round(4))
print('Cartesian (mm/step) of median diff', (J@(0.05*dff_med)*1e3).round(3), ' of 1.93x train', (J@(0.05*1.93*np.median(TR,0))*1e3).round(3))
# h191 distribution in phases for gate design
X,P,ep,tt=phases(Otr); _,_,_,_,hh,_=policy_forward(W0,X)
for k,m in P.items(): print(f"{k:26s} h191 mean {hh[m,191].mean():+.2f} p05 {np.percentile(hh[m,191],5):+.2f} p50 {np.median(hh[m,191]):+.2f} p95 {np.percentile(hh[m,191],95):+.2f}")
print('all train states h191 p05,p50,p95', np.percentile(hh[:,191],[5,50,95]).round(2))
```