HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent drive is phase-coded by its own arm configuration and ignores handle height. The open gripper therefore reaches the raised bar/rim about 10 steps early and about 5 cm inboard, lands on it, and the remaining downward push blocks the lateral slide that would free it.

The constructed target-geometry initial states match the 20 recorded target step-0 observations exactly, and the surrogate reproduces the recorded approach statistics:
- training geometry: crossing at step 25, 1.6 / 2.2 cm inboard (recorded median 1.6 cm);
- target geometry: crossing at step 15, 5.2 / 5.1 cm inboard (recorded 5.0 cm).

Only 7% of target-geometry starts have both arms within 3 cm, against 51% in training geometry. This gives me a quantitative offline check on 100 initial states: an edit works if the target-geometry crossing statistics move to the training-geometry ones. Now I'll compare two fundamentally different levers:
- (A) an output-side constant upward Cartesian command offset (b2 along each arm's pseudo-inverse "up" direction, 5-20 mm);
- (B) an input-side proprioceptive recalibration, a constant offset of perceived joint and eef inputs equal to the arm being ±2.8 cm lower or higher, implemented as b0 += W0·Δx.

A lever is good if it brings the target crossing median to about -2 cm without large changes in training geometry.

```python
import copy
U_UP={}
for r in (0,1):
    ua=up_dir(Sa[::5],r); U_UP[r]=ua.mean(0)   # rad per m of upward eef motion
def edit_out_bias(Wd, X_mm):
    W2=copy.deepcopy(Wd); b2=W2['b2'].copy()
    for r in (0,1):
        rows=slice(0,7) if r==0 else slice(8,15)
        b2[rows]+= U_UP[r]*(X_mm/1000)/0.05
    W2['b2']=b2; return W2
qbar={r:(Sa[:,19:26] if r==0 else Sa[:,69:76]).mean(0) for r in (0,1)}
DQ={}
for r in (0,1):
    _,dq=virtual_robot_shift(Sa[::10],r,np.array([0,0,0.028])); DQ[r]=dq.mean(0)  # dq that moves eef DOWN 2.8cm
def proprio_dx(sign):
    """sign=+1: perceived arm 2.8cm lower than real; -1: higher"""
    dx=np.zeros(119)
    for r in (0,1):
        qb=19 if r==0 else 69; dq=sign*DQ[r]; qb_=qbar[r]
        dx[qb:qb+7]=dq; dx[qb+7:qb+14]=-np.sin(qb_)*dq; dx[qb+14:qb+21]=np.cos(qb_)*dq
        dx[qb+37]=-sign*0.028
    return dx
def edit_in_offset(Wd, dx):
    W2=copy.deepcopy(Wd); W2['b0']=W2['b0']+W2['W0']@(dx/sd); return W2
cands={'A up 5mm':edit_out_bias(Wt,5),'A up 10mm':edit_out_bias(Wt,10),'A up 15mm':edit_out_bias(Wt,15),'A up 20mm':edit_out_bias(Wt,20),
       'B perceive lower':edit_in_offset(Wt,proprio_dx(+1)),'B perceive higher':edit_in_offset(Wt,proprio_dx(-1))}
for nm,Wc in cands.items():
    r1,_,_=crossing_stats(Wc,init_tg); summarize(r1,nm+' | TARGET')
    r2,_,_=crossing_stats(Wc,init_tr); summarize(r2,nm+' | TRAIN ')
```