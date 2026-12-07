HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise the lateral/yaw feedback of the policy (joints 0, 2, 4, 6). The vertical-plane rows also need attention, but because joint 1 is clipped on the approach, scaling them shifts the direction of the approach, and no single candidate I have passes every bar I set.

None of the three passes. C fails the x/z ratio (0.64 to 0.76, bar 0.8) but passes the (x, z) cosine (0.995 to 0.998), the delay-only bar (12 of 480) and the hold height (99% above 0.845). F fails the delay-only bar (51 of 480, 10.6%, held stability 0.68), and G fails the near cosine (0.898). I set the bars before looking, and they disagree about what is wrong, so I will not keep tuning them. I am also aware that I have now looked at many candidates and several criteria (B, C, D, F, G, the uniform A and s values, the two rejected families), so I must describe the final choice honestly.

The original policy gives its own reading of the conflict, and I can turn it into one number that is easier to interpret than a ratio. The band-averaged closing rates along the height, taken as a one-dimensional relation dx/dh, predict how much x error is left when the hand reaches 5 cm above the cube, starting from the mean of 12 cm at 20 cm height. This is only a coarse data model, so I will calibrate it first: if it predicts little x error for the original (which in training does grasp) and a large one for B (known to be wrong by its direction), then its result for C, F and G is worth something. I compare the x error left with the grasp tolerance seen in training, the spread of |gtc_x| at the first lift. The choice rule, fixed now: among the candidates whose predicted leftover x error is within 1 cm of the original and whose delay-only failures are at most 5%, take the one with the fewest delay-only failures. If no candidate qualifies, I keep the original vertical rows (F) and report it as the weaker option. This looks at no new candidates. Before I look at any result I also drop the saved B: it is not the submission any more.

```python
drop_edit('W2'); drop_edit('b2'); print('edits dropped, edited:',edited())
def predict_x(W,gain=1.22):
    edges=np.array([0.2,0.15,0.12,0.10,0.085,0.07,0.06,0.05]); x=0.12; path=[]
    v=gain*vel(W,XF); hX=-XF[:,9]
    for lo,hi in zip(edges[1:],edges[:-1]):
        m=(hX>=lo)&(hX<hi); Xb=XF[m]; gx=Xb[:,7]; h_=hX[m]
        rx=(v[m][:,0]*np.sign(gx)/(np.abs(gx)+5e-3)).mean(); rz=(-v[m][:,2]/h_).mean()   # closing rates per unit of error
        dh=hi-lo; hm=(lo+hi)/2; x=x*np.exp(-(rx/rz)*dh/hm*1.0) ; path.append(round(float(x),3))
    return np.array(path)
print('training reference |gtc_x| at first lift: median, 90th',np.round(np.median([np.abs(tr['obs'][e][int(np.argmax(tr['is_success'][e])),7]) for e in range(100) if tr['success'][e]]),3),np.round(np.percentile([np.abs(tr['obs'][e][int(np.argmax(tr['is_success'][e])),7]) for e in range(100) if tr['success'][e]],90),3))
po=predict_x(P); print('original predicted x(h) at edges',po[-1],po)
print('bar (original +1cm at h=5cm):',round(float(po[-1]+0.01),3))
res={}
for lab,svv in {'B (dropped)':sv(0.175,0.425),'C':sv(0.175,0.82),'F (lat only)':sv(0.175,1.0),'G':sv(0.175,0.82,r1=r1G)}.items():
    p=predict_x(vecscale(svv)); res[lab]=p[-1]; print(lab,'x left at h=5cm',p[-1],'full',p)
open('/work/notes.md','a').write('''
## after run 25/26 (choice rule)
- B saved in run 22 was WRONG (joint 1 clipped: scaled row keeps clip at 1, hand descends without closing x). Dropped.
- None of C/F/G passes all bars set in run 25 (C: x/z ratio .64-.76; F: delay-only fails 51/480; G: near xz cos .898). Choosing by run 26 rule (predicted x error vs original, delay-only <=5%).
''')
```