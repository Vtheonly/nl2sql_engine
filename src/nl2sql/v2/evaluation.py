"""Execution evaluation retaining unsupported and abstained examples in all denominators."""
from collections import Counter,defaultdict
import time
import numpy as np
from nl2sql.evaluation.evaluator import EvalMetrics,results_equivalent,normalize_sql_em
from nl2sql.v2.runtime import bounded_execute
from nl2sql.v2.calibration import calibration_metrics
from nl2sql.utils.logging import get_resource_stats


class V2Metrics(EvalMetrics):
    unsupported_reasons:dict[str,int]={}
    confidence_metrics:dict={}


def evaluate_records(records,predict_fn,dataset_name='v2'):
    start=time.perf_counter();predictions=[];latencies=[];correct=0;answered=0;executable=0;exact=0
    by_source=defaultdict(lambda:[0,0]);by_difficulty=defaultdict(lambda:[0,0]);reasons=Counter()
    probabilities=[];labels=[]
    for record in records:
        t=time.perf_counter();result=predict_fn(record);latencies.append((time.perf_counter()-t)*1000)
        hit=False
        if result.get('sql') and not result.get('abstained'):
            answered+=1
            gok,grows,_,_=bounded_execute(record.db_path,record.sql)
            pok,prows,_,_=bounded_execute(record.db_path,result['sql'])
            executable+=int(pok)
            hit=bool(gok and pok and results_equivalent(record.sql,grows,prows))
            exact+=int(normalize_sql_em(record.sql)==normalize_sql_em(result['sql']))
        else:reasons[result.get('reason','abstained')]+=1
        correct+=int(hit)
        for group,key in ((by_source,record.source),(by_difficulty,record.difficulty)):
            group[key][0]+=1;group[key][1]+=int(hit)
        if result.get('confidence') is not None:
            probabilities.append(result['confidence']);labels.append(float(hit))
        predictions.append({'id':record.id,**result,'execution_correct':hit})
    total=len(records)
    breakdown=lambda group:{key:{'total':n,'execution_accuracy':h/max(1,n)} for key,(n,h) in group.items()}
    metric=V2Metrics(dataset_name=dataset_name,total_examples=total,
        executable_rate=executable/max(1,total),execution_accuracy=correct/max(1,total),
        exact_match=exact/max(1,total),r_ves=0.,p50_latency_ms=float(np.median(latencies)) if latencies else 0.,
        p95_latency_ms=float(np.percentile(latencies,95)) if latencies else 0.,
        throughput_qps=total/max(1e-6,time.perf_counter()-start),
        abstention_rate=(total-answered)/max(1,total),selective_execution_accuracy=correct/max(1,answered),
        by_source=breakdown(by_source),by_difficulty=breakdown(by_difficulty),resource_stats=get_resource_stats(),
        unsupported_reasons=dict(reasons),confidence_metrics=calibration_metrics(probabilities,labels) if probabilities else {})
    return metric,predictions
