"""Held-out binary calibration with an explicit selective-risk policy."""
import torch
from torch.nn import functional as F


def calibration_metrics(probabilities,labels):
    p=torch.as_tensor(probabilities,dtype=torch.float64); y=torch.as_tensor(labels,dtype=torch.float64)
    ece=0.
    for lo in torch.linspace(0,1,11)[:-1]:
        mask=(p>=lo)&(p<lo+.1 if lo<.9 else p<=1)
        if mask.any(): ece+=float(mask.float().mean()*abs(p[mask].mean()-y[mask].mean()))
    risk=[]
    for threshold in sorted(set(p.tolist()),reverse=True):
        chosen=p>=threshold
        risk.append({'threshold':threshold,'coverage':float(chosen.float().mean()),'risk':float(1-y[chosen].mean())})
    return {'brier':float(((p-y)**2).mean()),'ece':ece,'risk_coverage':risk,'examples':len(p)}


def calibrate(model,logits,labels,target_accuracy=.95,min_answers=20):
    x=torch.as_tensor(logits,dtype=torch.float64).detach().cpu()
    y=torch.as_tensor(labels,dtype=torch.float64).detach().cpu()
    if len(x)<2 or len(set(y.tolist()))<2:
        raise ValueError('Calibration needs held-out correct and incorrect candidates')
    log_temperature=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([log_temperature],max_iter=50,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss=F.binary_cross_entropy_with_logits(x/log_temperature.exp().clamp(.05,100),y)
        loss.backward();return loss
    optimizer.step(closure)
    temperature=float(log_temperature.exp().clamp(.05,100).detach())
    probabilities=torch.sigmoid(x/temperature)
    report=calibration_metrics(probabilities,y)
    feasible=[r for r in report['risk_coverage'] if 1-r['risk']>=target_accuracy and r['coverage']*len(y)>=min_answers]
    threshold=max(feasible,key=lambda r:r['coverage'])['threshold'] if feasible else 1.
    model.temperature.fill_(temperature);model.threshold.fill_(threshold);model.calibrated.fill_(True)
    report.update(temperature=temperature,threshold=threshold,target_accuracy=target_accuracy,min_answers=min_answers,
                  policy_feasible=bool(feasible),scope='held-out candidates; database-level generalization must be measured separately')
    report['metrics_scope']='temperature fitting set; independent calibration reliability not established'
    return report
