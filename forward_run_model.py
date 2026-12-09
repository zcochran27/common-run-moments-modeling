"""Gradient boosting for the concise forward-run notebook."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits


def fit_forward_run_model(frame, numeric_features, categorical_features, results,
                          rebuild=False):
    """Fit gradient boosting with leave-one-match-out probabilities."""
    results.mkdir(parents=True, exist_ok=True)
    feature_cols = numeric_features + categorical_features
    specification = {'numeric_features': numeric_features,
        'categorical_features': categorical_features,
        'rows': len(frame), 'match_ids': sorted(frame.match_id.unique().tolist()),
        'positive_rows': int(frame.label_any_forward_run.sum()),
        'data_fingerprint': str(pd.util.hash_pandas_object(
            frame[feature_cols+['match_id','player_id','possession_event_id','label_any_forward_run']],
            index=False).sum()),
        'model': {'max_iter':100, 'max_leaf_nodes':15, 'min_samples_leaf':80,
                  'l2_regularization':5, 'random_state':42}}
    config_path = results / 'model_specification.json'
    outputs = ['scored_snapshots.pkl', 'held_out_metrics.csv',
               'any_forward_run_model.joblib', 'selected_models.json']
    if (not rebuild and config_path.exists() and
        json.loads(config_path.read_text()) == specification and
        all((results / f).exists() for f in outputs)):
        return (pd.read_pickle(results / 'scored_snapshots.pkl'),
            pd.read_csv(results / 'held_out_metrics.csv'))
    values = frame[feature_cols].copy()
    values[categorical_features] = values[categorical_features].fillna('unknown')
    x = pd.get_dummies(values, columns=categorical_features, dtype=float)
    y = frame.label_any_forward_run.astype(int)
    scored = frame.copy()
    score_col = 'gradient_boosting_any_forward_run'
    folds = []
    for match_id in sorted(frame.match_id.unique()):
        train = frame.match_id.ne(match_id)
        test = ~train
        model = HistGradientBoostingClassifier(**specification['model'])
        with threadpool_limits(limits=1):
            model.fit(x.loc[train], y.loc[train])
            probability = model.predict_proba(x.loc[test])[:,1]
            scored.loc[test, score_col] = probability
            yy = y.loc[test]
            top = probability >= np.quantile(probability,.95)
            folds.append({'match_id':match_id,'rows':int(test.sum()),
                'base_rate':yy.mean(),'average_precision':average_precision_score(yy,probability),
                'roc_auc':roc_auc_score(yy,probability),'brier_score':brier_score_loss(yy,probability),
                'top_5pct_run_rate':yy.to_numpy()[top].mean()})
        (results / 'progress.json').write_text(json.dumps({
            'matches_completed':len(folds),'matches_total':frame.match_id.nunique(),
            'last_match_id':int(match_id)}))
    metrics=pd.DataFrame(folds)
    scored.to_pickle(results / 'scored_snapshots.pkl')
    metrics.to_csv(results / 'held_out_metrics.csv',index=False)
    final_model=HistGradientBoostingClassifier(**specification['model'])
    with threadpool_limits(limits=1): final_model.fit(x,y)
    joblib.dump({'model':final_model,'feature_columns':x.columns.tolist(),
        'numeric_features':numeric_features,'categorical_features':categorical_features,
        'training_match_ids':specification['match_ids'],'target':'label_any_forward_run'},
        results / 'any_forward_run_model.joblib')
    (results / 'selected_models.json').write_text(json.dumps({'any_forward_run':'gradient_boosting'}))
    config_path.write_text(json.dumps(specification,indent=2))
    return scored,metrics
