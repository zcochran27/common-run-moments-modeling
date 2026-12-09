"""Download SkillCorner data and build possession midpoint tracking snapshots."""
from pathlib import Path
import json
import shutil
from urllib.request import urlopen
import gc
import numpy as np
import pandas as pd
from kloppy import skillcorner

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/skillcorner'
RESULTS = ROOT / 'data/possession_snapshots'
MATCH_IDS = ([m['id'] for m in json.loads((DATA / 'matches.json').read_text(encoding='utf-8'))]
             if (DATA / 'matches.json').exists() else [])
RUN_TYPES = ['run_ahead_of_the_ball', 'behind']
HORIZON_FRAMES = 20

def download(relative):
    path = DATA / relative
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    endpoint = 'media.githubusercontent.com/media' if relative.endswith('.jsonl') else 'raw.githubusercontent.com'
    url = f'https://{endpoint}/SkillCorner/opendata/master/data/{relative}'
    print('Downloading', relative, flush=True)
    temporary = path.with_suffix(path.suffix + '.part')
    try:
        with urlopen(url, timeout=180) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path

def load_inputs(match_id):
    paths = {key: download(f'matches/{match_id}/{match_id}_{suffix}') for key, suffix in {
        'metadata': 'match.json', 'events': 'dynamic_events.csv',
        'phases': 'phases_of_play.csv', 'tracking': 'tracking_extrapolated.jsonl'}.items()}
    meta = json.loads(paths['metadata'].read_text(encoding='utf-8'))
    return meta, pd.read_csv(paths['events'], low_memory=False), pd.read_csv(paths['phases']), paths

def sample_raw_context(path, frame_ids):
    """Preserve possession-player and visibility fields that kloppy's wide table omits."""
    wanted = set(frame_ids)
    context = {}
    with path.open(encoding='utf-8') as source:
        for line in source:
            frame = json.loads(line)
            if frame['frame'] in wanted:
                context[frame['frame']] = frame
    return context

def make_snapshots(match_id, rebuild=False):
    """One midpoint situation per recorded possession and eligible off-ball player."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    cache = RESULTS / f'{match_id}_snapshots_relaxed.pkl'
    if cache.exists() and not rebuild:
        return pd.read_pickle(cache)
    meta, events, phases, paths = load_inputs(match_id)
    possessions = events.loc[events.event_type.eq('player_possession')].sort_values('frame_start')
    midpoint_frames = {p.event_id: int(np.floor((p.frame_start+p.frame_end)/2))
                       for p in possessions.itertuples()}
    wanted = {f + lag for f in midpoint_frames.values() for lag in (0,-10,-20)}
    # Parse only the original 10-Hz midpoint and lag frames through kloppy.
    # This keeps memory small without downsampling short possessions away.
    context = sample_raw_context(paths['tracking'], wanted)
    subset_path = RESULTS / f'{match_id}_midpoint_tracking.jsonl'
    print('Parsing possession midpoint/history tracking with kloppy:', match_id, flush=True)
    try:
        with subset_path.open('w', encoding='utf-8') as subset:
            for f in sorted(context):
                subset.write(json.dumps(context[f])+'\n')
        dataset = skillcorner.load(meta_data=paths['metadata'], raw_data=subset_path,
            coordinates='skillcorner', sample_rate=None, limit=None)
        tracking = dataset.to_df()
        del dataset
    finally:
        subset_path.unlink(missing_ok=True)
    gc.collect()
    players = {int(p['id']): p for p in meta['players']}
    player_ids = [p for p in players if f'{p}_x' in tracking]
    xy_columns = [[f'{p}_x', f'{p}_y'] for p in player_ids]
    teams = np.array([players[p]['team_id'] for p in player_ids])
    goalkeepers = np.array([players[p]['player_role']['acronym'] == 'GK' for p in player_ids])
    positions = tracking[[c for pair in xy_columns for c in pair]].to_numpy().reshape(-1, len(player_ids), 2)
    frame_rows = {int(f): i for i, f in enumerate(tracking.frame_id)}
    # Attacking direction is stable for each team and half.
    directions = events.groupby(['team_id', 'period']).attacking_side.agg(lambda s: s.mode().iloc[0]).to_dict()
    phase_starts = phases.frame_start.to_numpy()
    possessions = events.loc[events.event_type.eq('player_possession')].sort_values('frame_start')
    selected = events.loc[events.event_type.eq('off_ball_run') & events.event_subtype.isin(RUN_TYPES)]
    targets = {(int(p), subtype): g.sort_values('frame_start')
               for (p, subtype), g in selected.groupby(['player_id', 'event_subtype'])}
    rows = []
    counters = {'sampled_frames': len(tracking), 'midpoint_and_history_frames': len(tracking), 'recorded_possessions': len(possessions),
                'midpoints_available': 0, 'unknown_carrier': 0,
                'poor_coverage_frames': 0, 'eligible_snapshots': 0}
    for possession in possessions.itertuples(index=False):
        frame_id = midpoint_frames[possession.event_id]
        if frame_id not in frame_rows or context[frame_id]['period'] != int(possession.period):
            continue
        counters['midpoints_available'] += 1
        i = frame_rows[frame_id]
        tracking_row = tracking.iloc[i]
        raw = context[frame_id]
        carrier_id = int(possession.player_id)
        if carrier_id not in players or carrier_id not in player_ids:
            counters['unknown_carrier'] += 1
            continue
        team = players[carrier_id]['team_id']
        period = int(possession.period)
        phase_idx = np.searchsorted(phase_starts, frame_id, side='right') - 1
        phase = phases.iloc[phase_idx] if phase_idx >= 0 else None
        phase_valid = (phase is not None and frame_id <= phase.frame_end and
                       int(phase.period) == period and int(phase.team_in_possession_id) == team)
        sign = 1 if directions[(team, period)] == 'left_to_right' else -1
        current = positions[i] * sign
        valid = np.isfinite(current).all(axis=1)
        visible = {int(p['player_id']): bool(p['is_detected']) for p in raw['player_data']}
        own = (teams == team) & valid
        opp = (teams != team) & valid
        opp_visible = sum(visible.get(player_ids[j], False) for j in np.flatnonzero(opp))
        if opp.sum() < 2 or (opp & ~goalkeepers).sum() < 1 or not valid[player_ids.index(carrier_id)]:
            counters['poor_coverage_frames'] += 1
            continue
        carrier_idx = player_ids.index(carrier_id)
        carrier = current[carrier_idx]
        previous_idx = frame_rows.get(frame_id - 10)
        lag_idx = frame_rows.get(frame_id - 20)
        history_available = (previous_idx is not None and lag_idx is not None and
            context[frame_id-10].get('period') == period and context[frame_id-20].get('period') == period)
        velocity = ((positions[previous_idx]-positions[lag_idx])*sign if history_available
                    else np.full_like(current,np.nan))
        defenders = current[opp]
        outfield_defenders = current[opp & ~goalkeepers]
        defensive_line = np.median(np.sort(outfield_defenders[:, 0])[-3:])
        ball_x = float(tracking_row.ball_x) * sign
        ball_available = np.isfinite(ball_x)
        offside_line = max(np.sort(defenders[:, 0])[-2], ball_x) if ball_available else np.sort(defenders[:, 0])[-2]
        carrier_def_distances = np.linalg.norm(defenders - carrier, axis=1)
        defensive_width = np.ptp(outfield_defenders[:, 1])
        defensive_depth = np.ptp(outfield_defenders[:, 0])
        for j in np.flatnonzero(own & ~goalkeepers):
            player_id = player_ids[j]
            if player_id == carrier_id:
                continue
            runner = current[j]
            vector = runner - carrier
            runner_def_distances = np.linalg.norm(defenders - runner, axis=1)
            ahead = defenders[:, 0] > runner[0]
            ahead_distances = np.linalg.norm(defenders[ahead] - runner, axis=1)
            line_vector = runner - carrier
            line_length = np.linalg.norm(line_vector)
            fractions = (defenders - carrier) @ line_vector / max(line_length ** 2, 1e-6)
            lateral = np.abs(np.cross(line_vector, defenders - carrier)) / max(line_length, 1e-6)
            corridor = (fractions > 0) & (fractions < 1) & (lateral < 2)
            onside_margin = offside_line - runner[0]
            # Mapping phase IDs is categorical, not a future result.
            row = {
                'match_id': match_id, 'period': period, 'frame_id': frame_id,
                'possession_event_id': possession.event_id,
                'possession_start_frame': int(possession.frame_start),
                'possession_end_frame': int(possession.frame_end),
                'label_end_frame': int(possession.frame_end + HORIZON_FRAMES),
                'phase_index': int(phase['index']) if phase_valid else -1, 'team_id': team, 'carrier_id': carrier_id,
                'player_id': player_id, 'player_name': players[player_id]['short_name'],
                'position': players[player_id]['player_role']['acronym'],
                'phase': phase.team_in_possession_phase_type if phase_valid else 'unknown',
                'opposition_phase': phase.team_out_of_possession_phase_type if phase_valid else 'unknown',
                'phase_context_available': int(phase_valid),
                'motion_history_available': int(history_available and np.isfinite(velocity[[j,carrier_idx]]).all()),
                'runner_detected': int(visible.get(player_id,False)),
                'carrier_detected': int(visible.get(carrier_id,False)),
                'teammates_tracked': int(own.sum()), 'opponents_tracked': int(opp.sum()),
                'estimated_offside': int(onside_margin < -.5),
                'ball_position_available': int(ball_available),
                'runner_x': runner[0], 'runner_y': runner[1],
                'carrier_x': carrier[0], 'carrier_y': carrier[1],
                'runner_width': abs(runner[1]), 'carrier_width': abs(carrier[1]),
                'relative_x': vector[0], 'relative_y': vector[1],
                'carrier_distance': line_length,
                'runner_speed_lagged': np.linalg.norm(velocity[j]),
                'runner_forward_speed_lagged': velocity[j, 0],
                'runner_lateral_speed_lagged': velocity[j, 1],
                'carrier_speed_lagged': np.linalg.norm(velocity[carrier_idx]),
                'carrier_forward_speed_lagged': velocity[carrier_idx, 0],
                'runner_nearest_defender': runner_def_distances.min(),
                'carrier_nearest_defender': carrier_def_distances.min(),
                'runner_defenders_5m': int((runner_def_distances < 5).sum()),
                'carrier_defenders_5m': int((carrier_def_distances < 5).sum()),
                'defenders_ahead': int(ahead.sum()),
                'space_ahead': ahead_distances.min() if len(ahead_distances) else 50,
                'defensive_line_x': defensive_line,
                'distance_to_defensive_line': defensive_line - runner[0],
                'defensive_width': defensive_width, 'defensive_depth': defensive_depth,
                'offside_margin': onside_margin, 'passing_lane_defenders': int(corridor.sum()),
                'teammates_ahead': int((current[own, 0] > runner[0]).sum()),
                'defenders_detected': opp_visible,
                'defender_detection_share': opp_visible / opp.sum(),
            }
            for run_type in RUN_TYPES:
                runs = targets.get((player_id, run_type))
                run = None
                matching = pd.DataFrame()
                if runs is not None:
                    matching = runs.loc[runs.period.eq(period) & runs.frame_start.between(
                        possession.frame_start, possession.frame_end + HORIZON_FRAMES)]
                    if len(matching):
                        run = matching.iloc[0]
                row[f'events_{run_type}'] = matching.event_id.tolist() if len(matching) else []
                row[f'run_count_{run_type}'] = len(matching)
                row[f'run_start_{run_type}'] = run.frame_start if run is not None else np.nan
                row[f'run_before_midpoint_{run_type}'] = bool(run is not None and run.frame_start <= frame_id)
                row[f'label_{run_type}'] = int(run is not None)
                row[f'event_{run_type}'] = run.event_id if run is not None else None
                row[f'xthreat_{run_type}'] = run.xthreat if run is not None else np.nan
            rows.append(row)
    snapshots = pd.DataFrame(rows)
    snapshots.to_pickle(cache)
    counters['eligible_snapshots'] = len(snapshots)
    counters.update({f'total_runs_{t}': int(selected.event_subtype.eq(t).sum()) for t in RUN_TYPES})
    counters.update({f'represented_runs_{t}': snapshots[f'events_{t}'].explode().dropna().nunique() for t in RUN_TYPES})
    (RESULTS / f'{match_id}_coverage_relaxed.json').write_text(json.dumps(counters, indent=2))
    print('Snapshots:', match_id, len(snapshots), counters, flush=True)
    return snapshots
