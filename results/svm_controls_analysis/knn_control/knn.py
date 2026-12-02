#!/usr/bin/env python3
"""New KNN reconstruction based on random_forest.py; original KNN source unavailable.
Run: python knn.py --family all --evaluate --output knn_results_20261110
"""
import argparse,json,platform,shutil,time
from pathlib import Path
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits
from random_forest import load_data,sha256,threshold_for_fpr,metrics,paired_interval,CATEGORICAL,ABLATE

# Fit categories and numeric scaling on training records only.
def pipeline(features,k,weights,jobs):
    return Pipeline([('encode',ColumnTransformer([
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATEGORICAL),
        ('num',StandardScaler(),[c for c in features if c not in CATEGORICAL])],sparse_threshold=0)),
        ('model',KNeighborsClassifier(n_neighbors=k,weights=weights,algorithm='brute',metric='euclidean',n_jobs=jobs))])

# Predict in batches to limit memory use.
def predict(model,frame,batch=2048):
    return np.concatenate([model.predict_proba(frame.iloc[i:i+batch])[:,1] for i in range(0,len(frame),batch)])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).parent/'data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--family',default='all');p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--neighbors',type=int,default=11);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--evaluate',action='store_true');p.add_argument('--resume',action='store_true')
    args=p.parse_args();seeds=[int(s) for s in args.seeds.split(',')]
    assert len(seeds)==len(set(seeds)) and args.neighbors>0 and args.jobs>0
    manifest,data,meta=load_data(args.data)
    families=manifest['families'] if args.family=='all' else args.family.split(',')
    assert set(families)<=set(manifest['families'])
    args.output.mkdir(exist_ok=args.resume,parents=True)
    config={'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'script_sha256':sha256(Path(__file__)),'rf_helper_sha256':sha256(Path(__file__).with_name('random_forest.py')),'manifest_sha256':sha256(args.data/'manifest.json'),'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'started_utc':pd.Timestamp.now(tz='UTC').isoformat(),'provenance':'New reconstruction; k=11 inferred from old uniform vote increments, not verified original setting. StandardScaler chosen explicitly. Seeds are repeat labels: deterministic KNN has no random_state and uses a fixed split and row order.'}
    if args.resume:
        old=json.loads((args.output/'run.json').read_text())
        for k in ['script_sha256','rf_helper_sha256','manifest_sha256']:assert old[k]==config[k]
        for k in ['family','seeds','neighbors','jobs','evaluate']:assert old['arguments'][k]==config['arguments'][k]
    else:
        (args.output/'run.json').write_text(json.dumps(config,indent=2))
        for name in ['knn.py','random_forest.py']:shutil.copy2(Path(__file__).with_name(name),args.output/name)
    rows=[];timings=[];intervals=[]
    for family in families:
        # The excluded family must not appear during fitting or selection.
        tm=meta['train'].attack_cat.ne(family);vmask=meta['validation'].attack_cat.ne(family)
        tr=data['train'].loc[tm];va=data['validation'].loc[vmask];vm=meta['validation'].loc[vmask]
        fd=args.output/family;fd.mkdir(exist_ok=True)
        print(f'{family}: train={len(tr)}, validation={len(va)}',flush=True)
        candidates=[]
        if args.resume and (fd/'selection.json').exists():
            candidates=json.loads((fd/'selection.json').read_text())
        else:
            # Match RF's small validation search and share the choice with Q2.
            for weight in ['uniform','distance']:
                start=time.perf_counter();m=pipeline(manifest['features'],args.neighbors,weight,args.jobs)
                m.fit(tr[manifest['features']],tr.label);pv=predict(m,va[manifest['features']])
                threshold=threshold_for_fpr(pv,vm.attack_cat.eq('Normal'),.01)
                score=metrics(va.label,pv,vm.attack_cat,threshold,family)['seen_recall']
                candidates.append(dict(weights=weight,seen_recall=score,threshold=threshold,seconds=time.perf_counter()-start))
                print('selection',candidates[-1],flush=True)
            (fd/'selection.json').write_text(json.dumps(candidates,indent=2))
        weight=max(candidates,key=lambda c:c['seen_recall'])['weights']
        paired={'Q1':[],'Q2':[]}
        for question in ['Q1','Q2']:
            features=[c for c in manifest['features'] if question=='Q1' or c not in ABLATE]
            for seed in seeds:
                rd=fd/f'{question}_{seed}';rd.mkdir(exist_ok=True)
                if args.resume and (rd/'complete.json').exists():
                    record=json.loads((rd/'complete.json').read_text());rows+=record['metrics'];timings.append(record['timing'])
                    if args.evaluate:paired[question].append(np.load(rd/'test.npz')['prediction'])
                    continue
                # Seeds label genuine repeated executions, not new random splits.
                start=time.perf_counter();m=pipeline(features,args.neighbors,weight,args.jobs)
                m.fit(tr[features],tr.label);fit_seconds=time.perf_counter()-start
                t=time.perf_counter();pv=predict(m,va[features]);val_seconds=time.perf_counter()-t
                threshold=threshold_for_fpr(pv,vm.attack_cat.eq('Normal'),.01)
                local=[dict(family=family,question=question,seed=seed,split='validation',**metrics(va.label,pv,vm.attack_cat,threshold,family))]
                np.savez_compressed(rd/'validation.npz',score=pv,prediction=pv>threshold,source_id=vm.source_id.to_numpy())
                test_seconds=None
                if args.evaluate:
                    # Evaluate only after settings and threshold have been fixed.
                    t=time.perf_counter();pt=predict(m,data['test'][features]);test_seconds=time.perf_counter()-t
                    local.append(dict(family=family,question=question,seed=seed,split='test',**metrics(data['test'].label,pt,meta['test'].attack_cat,threshold,family)))
                    paired[question].append((pt>threshold).astype(float))
                    np.savez_compressed(rd/'test.npz',score=pt,prediction=pt>threshold,source_id=meta['test'].source_id.to_numpy())
                # One complete fitted pipeline per configuration is enough to reload.
                if seed==seeds[0]:joblib.dump(m,fd/f'{question}_pipeline.joblib',compress=3)
                record=dict(family=family,question=question,seed=seed,weights=weight,n_neighbors=args.neighbors,fit_seconds=fit_seconds,validation_predict_seconds=val_seconds,test_predict_seconds=test_seconds,total_seconds=time.perf_counter()-start)
                rows+=local;timings.append(record)
                (rd/'complete.json').write_text(json.dumps(dict(metrics=local,timing=record),indent=2))
                pd.DataFrame(rows).to_csv(args.output/'metrics.csv',index=False);pd.DataFrame(timings).to_csv(args.output/'timings.csv',index=False)
                print(f'COMPLETE {family} {question} seed {seed}: {record["total_seconds"]:.1f}s',flush=True)
        if args.evaluate:intervals.append(paired_interval(meta['test'],paired['Q1'],paired['Q2'],family))
        pd.DataFrame(intervals).to_csv(args.output/'paired_intervals.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(args.output/'metrics.csv',index=False)
    cols=['unseen_recall','seen_recall','fpr','accuracy','binary_f1','average_precision']
    df.groupby(['family','question','split'])[cols].agg(['mean','std']).to_csv(args.output/'summary.csv')
    (args.output/'COMPLETE').write_text(pd.Timestamp.now(tz='UTC').isoformat())

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
