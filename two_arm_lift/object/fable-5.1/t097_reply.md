HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The discrepancy is in the zdot unit C0, not the new gripper unit: my rebuild used build_float's default vthr=0.006 m/s (0.3 mm/step) whereas the saved candidate 2 was evidently built with a wider stationarity window (notes: |zdot| < 0.6 mm/step, i.e. vthr=0.012). I will recover the exact parameters of the saved edit by comparing the saved W0 rows/biases of the gate units with the formulae (vthr, K, Kv, Kp, band, lift_thr), then rebuild candidate 3 with the identical parameters so that the only change is the added gripper-open condition.

```python
Ws = Wcur
# recover vthr from C0: b0 = Kv*(Jz@mu[40:47] + vthr); W0 row = Kv*Jz*sd
Kv_rec = Ws['W0'][C0,41]/(Jz0m[1]*sd[41]); vthr_rec = Ws['b0'][C0]/Kv_rec - Jz0m@mu[40:47]
Kv_rec_p = -Ws['W0'][Cp0,41]/(Jz0m[1]*sd[41]); vthr_rec_p = -Ws['b0'][Cp0]/Kv_rec_p - Jz0m@mu[40:47]   # Cp0: pre = -Kv*(zdot - vthr) -> b0 = -Kv*(Jz@mu - vthr)
K_rec = Ws['W0'][A0,15]/sd[15]; bandlo = mu[15] - Ws['b0'][A0]/K_rec
K_recB = -Ws['W0'][B0,15]/sd[15]; bandhi = mu[15] + Ws['b0'][B0]/K_recB
Kp_rec = -Ws['W0'][LU,2]/sd[2]; lift_rec = Ws['b0'][LU]/Kp_rec + mu[2]
print('Kv',Kv_rec, 'vthr(C0)',vthr_rec, 'Kv(Cp0)',Kv_rec_p,'vthr(Cp0)',-vthr_rec_p)
print('K',K_rec,'band',bandlo,bandhi,'Kp',Kp_rec,'lift_thr',lift_rec,'G',Ws['W1'][G0,A0],'b1',Ws['b1'][G0])
# same for arm1
Kv1 = Ws['W0'][C1,91]/(Jz1m[1]*sd[91]); vthr1 = Ws['b0'][C1]/Kv1 - Jz1m@mu[90:97]; print('arm1 Kv',Kv1,'vthr',vthr1, 'K1', Ws['W0'][A1,18]/sd[18], 'band', mu[18]-Ws['b0'][A1]/(Ws['W0'][A1,18]/sd[18]))
```