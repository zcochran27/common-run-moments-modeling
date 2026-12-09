"""Player-level running frequencies in common run situations."""
import json
import numpy as np
import pandas as pd
from run_opportunities import DATA, RESULTS, RUN_TYPES


def summarize_common_runs(scored=None, quantile=.95, results=RESULTS, run_types=RUN_TYPES, data=DATA):
    if scored is None:
        scored = pd.read_pickle(results / 'scored_snapshots.pkl')
    models = json.loads((results / 'selected_models.json').read_text())
    run_values = []
    for match_id in scored.match_id.unique():
        events = pd.read_csv(data / f'matches/{match_id}/{match_id}_dynamic_events.csv',
            usecols=['event_id', 'player_id', 'event_type', 'xthreat'])
        run_values.append(events.loc[events.event_type.eq('off_ball_run'),
            ['event_id', 'player_id', 'xthreat']].assign(match_id=match_id))
    run_values = pd.concat(run_values, ignore_index=True)
    run_values['xthreat'] = pd.to_numeric(run_values.xthreat, errors='coerce')
    exposure = scored.groupby('player_id').agg(
        player_name=('player_name', lambda x: x.mode().iloc[0]),
        primary_position=('position', lambda x: x.mode().iloc[0]),
        matches=('match_id', 'nunique'), eligible_possessions=('possession_event_id', 'size'))
    summaries, thresholds = [], []
    for run_type in run_types:
        score = f'{models[run_type]}_{run_type}'
        threshold = scored[score].quantile(quantile)
        common = scored.loc[scored[score].ge(threshold)].copy()
        thresholds.append({'run_type': run_type, 'model': models[run_type],
            'quantile': quantile, 'probability_threshold': threshold,
            'common_possessions': len(common), 'all_possessions': len(scored)})
        summary = common.groupby('player_id').agg(
            common_possessions=('possession_event_id', 'size'),
            matches_with_common_situations=('match_id', 'nunique'),
            actual_run_possessions=(f'label_{run_type}', 'sum'),
            expected_run_possessions=(score, 'sum'),
            mean_common_probability=(score, 'mean'))
        # One run may label several possession moments: count its identity only once.
        linked = common[['player_id', 'match_id', f'events_{run_type}']].explode(f'events_{run_type}')
        linked = linked.dropna().drop_duplicates(['player_id', 'match_id', f'events_{run_type}'])
        distinct = linked.groupby('player_id').size().rename('distinct_runs_in_common_situations')
        valued = linked.rename(columns={f'events_{run_type}': 'event_id'}).merge(
            run_values, on=['player_id', 'match_id', 'event_id'], how='left', validate='one_to_one')
        threat = valued.groupby('player_id').agg(
            runs_with_xthreat=('xthreat', 'count'),
            total_run_xthreat=('xthreat', lambda x: x.sum(min_count=1)),
            mean_run_xthreat=('xthreat', 'mean'))
        result = exposure.join(summary).join(distinct).join(threat)
        counts = ['common_possessions','matches_with_common_situations','actual_run_possessions',
                  'distinct_runs_in_common_situations', 'runs_with_xthreat']
        result[counts] = result[counts].fillna(0).astype(int)
        result.loc[result.distinct_runs_in_common_situations.eq(0), 'total_run_xthreat'] = 0
        result['expected_run_possessions'] = result.expected_run_possessions.fillna(0)
        result['common_share_pct'] = 100 * result.common_possessions / result.eligible_possessions
        result['common_run_rate_pct'] = 100 * result.actual_run_possessions / result.common_possessions.replace(0,np.nan)
        result['run_possessions_above_expected'] = result.actual_run_possessions - result.expected_run_possessions
        result['actual_to_expected_ratio'] = result.actual_run_possessions / result.expected_run_possessions.replace(0,np.nan)
        result['run_type'] = run_type
        result['probability_threshold'] = threshold
        summaries.append(result.reset_index())
    players = pd.concat(summaries, ignore_index=True)
    thresholds = pd.DataFrame(thresholds)
    players.to_csv(results / 'player_common_run_summary.csv', index=False)
    thresholds.to_csv(results / 'common_run_thresholds.csv', index=False)
    return players, thresholds


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    players, thresholds = summarize_common_runs()
    print(thresholds.to_string(index=False))
    for run_type in RUN_TYPES:
        print('\n', run_type)
        print(players.loc[players.run_type.eq(run_type) & players.common_possessions.ge(20)]
            .sort_values(['actual_run_possessions','distinct_runs_in_common_situations'], ascending=False)
            [['player_name','common_possessions','actual_run_possessions',
              'distinct_runs_in_common_situations','common_run_rate_pct',
              'expected_run_possessions','run_possessions_above_expected','actual_to_expected_ratio']]
            .head(10).round(2).to_string(index=False))
