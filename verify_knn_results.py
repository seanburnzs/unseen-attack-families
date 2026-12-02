"""Recompute results from saved predictions without fitting models again."""
import json,re
from pathlib import Path
import numpy as np,pandas as pd,joblib
from knn import predict
from random_forest import load_data,sha256,threshold_for_fpr,metrics,paired_interval
from threadpoolctl import threadpool_limits
root=Path(__file__).parent;out=root/'results/knn'
manifest,data,meta=load_data(root/'data');run=json.loads((out/'run.json').read_text())
assert (out/'COMPLETE').exists(),'Evaluation still incomplete'
assert sha256(out/'knn.py')==run['script_sha256']
assert sha256(out/'random_forest.py')==run['rf_helper_sha256']
assert sha256(root/'data'/'manifest.json')==run['manifest_sha256']
df=pd.read_csv(out/'metrics.csv');test=df[df.split=='test']
expected={(f,q,s) for f in manifest['families'] for q in ['Q1','Q2'] for s in [42,43,44]}
assert len(df)==108 and len(test)==54 and set(zip(test.family,test.question,test.seed))==expected
validation=df[df.split=='validation']
assert len(validation)==54 and set(zip(validation.family,validation.question,validation.seed))==expected
intervals=pd.read_csv(out/'paired_intervals.csv').set_index('family')
reloaded=0
for family in manifest['families']:
 vm=meta['validation'][meta['validation'].attack_cat.ne(family)];va=data['validation'].loc[vm.index]
 paired={'Q1':[],'Q2':[]}
 for q in ['Q1','Q2']:
  first=None
  for seed in [42,43,44]:
   d=out/family/f'{q}_{seed}'
   with np.load(d/'validation.npz') as a:
    assert np.array_equal(a['source_id'],vm.source_id)
    threshold=threshold_for_fpr(a['score'],vm.attack_cat.eq('Normal'),.01)
    assert (a['score'][vm.attack_cat.eq('Normal')]>threshold).mean()<=.01
    assert np.array_equal(a['prediction'],a['score']>threshold)
    saved_val=validation[(validation.family==family)&(validation.question==q)&(validation.seed==seed)].iloc[0]
    for k,v in metrics(va.label,a['score'],vm.attack_cat,threshold,family).items():
     if v is not None:assert np.isclose(v,saved_val[k],atol=1e-12),(family,q,seed,'validation',k)
   with np.load(d/'test.npz') as a:
    assert np.array_equal(a['source_id'],meta['test'].source_id)
    assert np.isfinite(a['score']).all()
    assert np.array_equal(a['prediction'],a['score']>threshold)
    row=metrics(data['test'].label,a['score'],meta['test'].attack_cat,threshold,family)
    saved=test[(test.family==family)&(test.question==q)&(test.seed==seed)].iloc[0]
    for k,v in row.items():
     if v is not None:assert np.isclose(v,saved[k],atol=1e-12),(family,q,seed,k)
    if first is None:first=a['score'].copy()
    else:assert np.array_equal(first,a['score']),(family,q,'repeat scores differ')
    paired[q].append(a['prediction'].copy())
  # Reload the fitted pipeline and reproduce a small test batch.
  # The fitted pipelines store the training data, so they are not in the
  # repository; this step runs only when they are present (after a rerun).
  pipeline_path=out/family/f'{q}_pipeline.joblib'
  if pipeline_path.exists():
   m=joblib.load(pipeline_path)
   candidates=json.loads((out/family/'selection.json').read_text())
   assert m.named_steps['model'].weights==max(candidates,key=lambda c:c['seen_recall'])['weights']
   assert m.named_steps['model'].n_samples_fit_==meta['train'].attack_cat.ne(family).sum()
   with threadpool_limits(limits=4):p=predict(m,data['test'].iloc[:32])
   assert np.allclose(p,first[:32],atol=1e-10)
   reloaded+=1
 interval=paired_interval(meta['test'],paired['Q1'],paired['Q2'],family)
 for k in ['difference','ci95_low','ci95_high']:assert np.isclose(interval[k],intervals.loc[family,k],atol=1e-12)
print(f'PASS: all 54 fits; 108 metric rows; validation thresholds; prediction identities; exact score equality across repetitions; {reloaded} reloaded pipelines (0 if not present); nine paired intervals; code/data hashes')
# Compare the new results with historic output without altering either experiment.
old=(Path(__file__).parent/'results/knn/historical_output/first_runs.txt').read_text()
new=(Path(__file__).parent/'results/knn/historical_output/later_runs.txt').read_text()
pat=r'Q([12]) seed 42: test FPR=([\d.]+), seen recall=([\d.]+), unseen recall=([\d.]+)'
hist={}
for block in re.split(r'python knn.py --family ',old)[1:]:
 f=block.split()[0]
 for q,fp,se,un in re.findall(pat,block):hist[f,'Q'+q]={'fpr':float(fp),'seen_recall':float(se),'unseen_recall':float(un)}
matches=re.findall(pat,new)
for i,f in enumerate(['Analysis','DoS','Exploits','Shellcode','Worms']):
 for q,fp,se,un in matches[i*2:i*2+2]:hist[f,'Q'+q]={'fpr':float(fp),'seen_recall':float(se),'unseen_recall':float(un)}
comparison=[];report=[]
for (f,q),h in hist.items():
 row=test[(test.family==f)&(test.question==q)&(test.seed==42)].iloc[0]
 for metric,v in h.items():comparison.append(dict(family=f,question=q,metric=metric,historic_value=v,new_value=row[metric],difference_pp=100*(row[metric]-v),historic_precision='4 decimals' if metric!='unseen_recall' else 'full displayed'))
pd.DataFrame(comparison).to_csv(out/'historical_comparison.csv',index=False)
for f in manifest['families']:
 a=test[(test.family==f)&(test.question=='Q1')].iloc[0];b=test[(test.family==f)&(test.question=='Q2')].iloc[0]
 report.append(dict(family=f,Q1_unseen=100*a.unseen_recall,Q2_unseen=100*b.unseen_recall,delta_pp=100*(b.unseen_recall-a.unseen_recall),Q1_seen=100*a.seen_recall,Q2_seen=100*b.seen_recall,Q1_fpr=100*a.fpr,Q2_fpr=100*b.fpr,ci_low=100*intervals.loc[f,'ci95_low'],ci_high=100*intervals.loc[f,'ci95_high']))
(out/'report_results.json').write_text(json.dumps(report,indent=2))
(out/'VERIFIED').write_text(pd.Timestamp.now(tz='UTC').isoformat())
print(json.dumps(report,indent=2))
