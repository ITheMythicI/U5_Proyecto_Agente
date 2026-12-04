"""Read-only source audit and independent, reproducible experimental closure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, log_loss)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/experimental_phase_ml'
O12 = BASE / 'o12_lr_position/runs/20261130_233048'
OUT = BASE / 'cierre_experimental_o12'
RUNS = {
    'O5-FAST': BASE / 'o5_fast/runs/20261130_083832',
    'O6': BASE / 'o6_final/runs/20261130_215353',
    'O7': BASE / 'o7_lr_balanced/runs/20261130_223807',
    'O8': BASE / 'o8_lr_advanced/runs/20261130_224823',
    'O9': BASE / 'o9_lr_advanced/runs/20261130_230051',
    'O10': BASE / 'o10_lr_final/runs/20261130_230856',
    'O11': BASE / 'o11_lr_context/runs/20261130_231923',
    'O12': O12,
}
LABELS = {'1x2': ['Empate', 'Local', 'Visita'], 'over_under': ['Over', 'Under'], 'btts': ['No', 'Si']}
TARGETS = {'1x2': 'resultado_1x2', 'over_under': 'target_over_under', 'btts': 'target_btts'}
SELECTED = {
    '1x2': ('O11', '1x2_o9_players'),
    'double_chance': ('O11', '1x2_o9_players'),
    'over_under': ('O8', 'over_under_o8_compact'),
    'btts': ('O8', 'btts_o8_full'),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def integrity():
    before = json.loads((O12 / 'operational_before.json').read_text(encoding='utf-8'))
    after = json.loads((O12 / 'operational_after.json').read_text(encoding='utf-8'))
    def normalize(obj):
        return {name.replace('\\', '/').lower(): (int(info['size_bytes']), info['sha256'].lower()) for name, info in obj.items()}
    baseline, end = normalize(before), normalize(after)
    if len(baseline) != 16 or baseline != end:
        raise ValueError('operational_inventory_mismatch_before_after')
    current = {}
    for name in baseline:
        path = ROOT / name
        if not path.is_file():
            raise ValueError(f'operational_file_missing:{name}')
        current[name] = (path.stat().st_size, sha(path))
    if current != baseline:
        raise ValueError(f'operational_file_changed:{[n for n in baseline if baseline[n] != current[n]]}')
    return {'files': 16, 'identical_before_after_current': 16, 'items': [{'path': n, 'size_bytes': v[0], 'sha256': v[1]} for n, v in sorted(current.items())]}


def score_prediction(path, mode):
    data = pd.read_csv(path)
    labels = LABELS[mode]
    if len(data) != 1140 or data.match_id.isna().any() or data.match_id.duplicated().any():
        raise ValueError(f'incomplete_or_duplicate:{path}')
    if data.groupby('season').size().to_dict() != {2021: 380, 2022: 380, 2023: 380}:
        raise ValueError(f'wrong_seasons:{path}')
    if not set(data.actual).issubset(labels) or not set(data.predicted).issubset(labels):
        raise ValueError(f'wrong_classes:{path}')
    p = data[['p_' + x.lower() for x in labels]].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-8):
        raise ValueError(f'bad_probabilities:{path}')
    report = classification_report(data.actual, data.predicted, labels=labels, output_dict=True, zero_division=0)
    folds = []
    for year in (2021, 2022, 2023):
        sub = data.loc[data.season == year]
        folds.append({'season': year, 'correct': int((sub.actual == sub.predicted).sum()), 'accuracy': float(accuracy_score(sub.actual, sub.predicted))})
    brier = float(np.mean(np.sum((p - pd.get_dummies(pd.Categorical(data.actual, categories=labels)).to_numpy()) ** 2, axis=1)))
    if len(labels) == 2:
        brier_binary = float(brier_score_loss((data.actual == labels[1]).astype(int), p[:, 1]))
    else:
        brier_binary = None
    result = {'matches': 1140, 'unique_matches': 1140, 'coverage': 1.0, 'correct': int((data.actual == data.predicted).sum()),
              'accuracy': float(accuracy_score(data.actual, data.predicted)),
              'f1_macro': float(f1_score(data.actual, data.predicted, labels=labels, average='macro', zero_division=0)),
              'balanced_accuracy': float(balanced_accuracy_score(data.actual, data.predicted)),
              'log_loss': float(log_loss(data.actual, p, labels=labels)), 'brier_multiclass': brier,
              'brier_binary': brier_binary, 'matrix_labels': labels,
              'confusion_matrix': confusion_matrix(data.actual, data.predicted, labels=labels).tolist(),
              'per_class': {label: {key: float(report[label][key]) for key in ('precision', 'recall', 'f1-score', 'support')} for label in labels},
              'folds': folds, 'prediction_sha256': sha(path)}
    return result, data


def verify_against_snapshot(data, snapshot, mode):
    target = TARGETS[mode]
    expected = snapshot.loc[snapshot.season.isin((2021, 2022, 2023)), ['match_id', 'season', 'home_score', 'away_score', target]]
    if len(expected) != 1140 or expected.match_id.duplicated().any():
        raise ValueError('snapshot_evaluation_incomplete')
    merged = data.merge(expected, on=['match_id', 'season'], how='outer', validate='one_to_one', indicator=True, suffixes=('_export', '_snapshot'))
    if not merged['_merge'].eq('both').all() or not merged.actual.eq(merged[target]).all():
        raise ValueError('export_label_or_match_mismatch')
    for score in ('home_score', 'away_score'):
        if not merged[f'{score}_export'].eq(merged[f'{score}_snapshot']).all():
            raise ValueError('export_score_mismatch')


def verify_baselines(snapshot):
    stored = pd.read_csv(O12 / 'baselines.csv')
    expected = []
    for mode, target in TARGETS.items():
        for year in (2021, 2022, 2023):
            train = snapshot.loc[snapshot.season < year, target]
            held = snapshot.loc[snapshot.season == year, target]
            majority = train.value_counts().idxmax()
            row = stored.loc[(stored['mode'] == mode) & (stored['year'] == year)]
            accuracy = float(held.eq(majority).mean())
            if len(row) != 1 or row.iloc[0]['training_majority'] != majority or not np.isclose(float(row.iloc[0]['accuracy']), accuracy):
                raise ValueError(f'baseline_mismatch:{mode}:{year}')
            expected.append({'mode': mode, 'year': year, 'training_majority': majority, 'correct': int(held.eq(majority).sum()), 'matches': len(held), 'accuracy': accuracy})
    return expected


def double_chance(data):
    combinations = {'1X': ('Local', 'Empate'), 'X2': ('Empate', 'Visita'), '12': ('Local', 'Visita')}
    probability = pd.DataFrame({name: data[['p_' + x.lower() for x in classes]].sum(axis=1) for name, classes in combinations.items()})
    chosen = probability.idxmax(axis=1)
    covered = [actual in combinations[pick] for actual, pick in zip(data.actual, chosen)]
    constant = {name: float(data.actual.isin(classes).mean()) for name, classes in combinations.items()}
    return {'correct': int(sum(covered)), 'matches': len(data), 'accuracy': float(np.mean(covered)),
            'constant_baselines': constant, 'selection_frequency': chosen.value_counts().to_dict(),
            'fold_accuracy': {str(year): float(np.mean([hit for hit, season in zip(covered, data.season) if season == year])) for year in (2021, 2022, 2023)}}


def historical():
    rows = []
    first_path = ROOT / 'reports/experimental_phase1/phase1_results.json'
    first = json.loads(first_path.read_text(encoding='utf-8'))
    e0 = first['e0_prior_reported_reference']
    rows.append({'stage': 'E0 prior', 'source': e0['source'], 'id': 'reported_reference',
                 'algorithm': 'prior project model', 'accuracy': e0['accuracy'], 'f1_macro': e0['macro_f1'],
                 'evaluation_period': 'prior reported split; not pooled with O4–O12'})
    for item in first['experiments']:
        rows.append({'stage': 'E0–E5 phase1', 'source': str(first_path.relative_to(ROOT)), 'id': item['experiment'],
                     'algorithm': item['algorithm'], 'feature_count': item['features'], 'accuracy': item['accuracy'],
                     'f1_macro': item['f1_macro'], 'evaluation_period': '2024 validation; not comparable by subtraction to O4–O12'})
    second_path = ROOT / 'reports/experimental_phase2/phase2_results.json'
    second = json.loads(second_path.read_text(encoding='utf-8'))
    for item in second['recency_search']:
        rows.append({'stage': 'phase2 recency', 'source': str(second_path.relative_to(ROOT)), 'id': item['label'],
                     'accuracy': item['mean_accuracy'], 'f1_macro': item['mean_f1_macro'],
                     'evaluation_period': 'development 2021–2023; mean of temporal folds'})
    p1_path = ROOT / 'reports/experimental_phase3/p1_results.json'
    p1 = json.loads(p1_path.read_text(encoding='utf-8'))
    for item in p1['p1_blocks']:
        rows.append({'stage': 'P1 development', 'source': str(p1_path.relative_to(ROOT)), 'id': item['label'],
                     'accuracy': item['mean_accuracy'], 'f1_macro': item['mean_f1_macro'],
                     'evaluation_period': 'development 2021–2023; mean of temporal folds'})
    for key, item in p1['frozen_2024'].items():
        rows.append({'stage': 'P1 2024 observed', 'source': str(p1_path.relative_to(ROOT)), 'id': key,
                     'feature_count': item.get('features'), 'accuracy': item['accuracy'], 'f1_macro': item['f1_macro'],
                     'evaluation_period': '2024 validation; already observed, no new selection'})
    o4_path = ROOT / 'data/experimental/orchestration/deterministic/final_report.json'
    o4 = json.loads(o4_path.read_text(encoding='utf-8'))
    for item in o4['experiments']:
        rows.append({'stage': 'O4-D', 'source': str(o4_path.relative_to(ROOT)), 'id': item['phase'],
                     'algorithm': item['algorithm'], 'feature_count': len(item['features']),
                     'accuracy': item['accuracy'], 'f1_macro': item['f1_macro'],
                     'evaluation_period': '2021–2023', 'later_disallowed_by_professor': item['algorithm'] != 'LogisticRegression'})
    for stage, directory in RUNS.items():
        source = directory / 'results.csv'
        if not source.exists():
            continue
        for item in pd.read_csv(source).to_dict('records'):
            row = {'stage': stage, 'source': str(source.relative_to(ROOT)), **item}
            row['evaluation_period'] = '2021–2023'
            if stage in {'O7', 'O8', 'O9', 'O10', 'O11', 'O12'}:
                row['algorithm'] = 'LogisticRegression'
                row['class_weight'] = 'balanced'
            else:
                row['class_weight'] = str(item.get('inner_parameter_grid', ''))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'historial_experimentos.csv', index=False)
    return rows


def selected_procedure(mode, stage, identifier, audit):
    directory = RUNS[stage]
    result = next(x for x in json.loads((directory / 'results.json').read_text(encoding='utf-8')) if x['id'] == identifier)
    prediction = directory / f'predictions_{identifier}.csv'
    scores, data = score_prediction(prediction, '1x2' if mode == 'double_chance' else mode)
    folds = result['folds']
    parameter_options = [fold['parameters'] for fold in folds]
    if any(setting != parameter_options[0] for setting in parameter_options[1:]):
        raise ValueError(f'not_a_single_frozen_configuration:{identifier}')
    scripts = [ROOT / 'docker/deterministic/o7_runner.py']
    for script in ('o8_runner.py', 'o9_runner.py', 'o11_runner.py'):
        if stage == 'O8' and script == 'o8_runner.py' or stage == 'O11' and script in ('o9_runner.py', 'o11_runner.py'):
            scripts.append(ROOT / 'docker/deterministic' / script)
    preparation = ['src/o7_prepare.py', 'src/o8_prepare.py'] if stage == 'O8' else ['src/o7_prepare.py', 'src/o9_prepare.py', 'src/o11_prepare.py']
    scripts.extend(ROOT / name for name in preparation)
    snapshot_dir = ROOT / ('data/experimental/o8_lr_advanced' if stage == 'O8' else 'data/experimental/o11_lr_context')
    snapshot_names = ['features_o8_v2.parquet', 'manifest_v2.json'] if stage == 'O8' else ['features_o11.parquet', 'manifest.json']
    sources = {str(x.relative_to(ROOT)): sha(x) for x in scripts + [snapshot_dir / n for n in snapshot_names] if x.is_file()}
    requirement = ROOT / 'docker/deterministic/requirements.txt'
    sources[str(requirement.relative_to(ROOT))] = sha(requirement)
    return {'mode': mode, 'stage': stage, 'identifier': identifier, 'algorithm': 'LogisticRegression', 'class_weight': 'balanced',
            'seed': 42, 'features': result['features'], 'feature_count': len(result['features']),
            'selection': 'The same configuration won all three historical inner selections; freeze it as a fixed configuration. No 2025 tuning.',
            'fixed_hyperparameters': parameter_options[0],
            'preprocessing': {'imputer': 'SimpleImputer(strategy=median), fit on training only',
                              'scaler': parameter_options[0]['scaler'],
                              'selector': 'none' if not parameter_options[0].get('select_k') else f"SelectKBest(k={parameter_options[0]['select_k']}) fit on training only",
                              'interaction': bool(parameter_options[0].get('interaction')),
                              'solver': 'saga', 'max_iter': parameter_options[0].get('max_iter', 1600),
                              'random_state': 42},
            'prediction_rule': 'argmax probabilities' if mode != 'double_chance' else 'argmax of 1X, X2, 12 summed 1X2 probabilities; fixed tie order 1X, X2, 12',
            'outer_fold_parameters_observed': {str(f['year']): f['parameters'] for f in folds},
            'outer_fold_classes': {str(f['year']): f['classes'] for f in folds},
            'outer_fold_convergence': {str(f['year']): f.get('converged', 'not_recorded') for f in folds},
            'historical_accuracy': double_chance(data)['accuracy'] if mode == 'double_chance' else scores['accuracy'],
            'historical_f1_macro': None if mode == 'double_chance' else scores['f1_macro'],
            'prediction_sha256': sha(prediction), 'source_sha256': sources,
            'training_protocol_2025': 'Use fixed hyperparameters above. Fit on 2019–2024 only after confirming a causal 2024 feature snapshot. Evaluate 2025 exactly once after explicit authorization. No 2024–2026 labels used for selection.',
            'feature_history_policy_2025': 'Frozen historical inputs through 2024 for every 2025 match; no in-season result updates. Validate coverage before evaluation.',
            'dependencies_pinned_for_docker': {'sklearn': '1.5.2', 'pandas': '2.2.3', 'numpy': '1.26.4', 'pyarrow': '17.0.0'},
            'dependency_version_observed_here': {'sklearn': sklearn_version, 'pandas': pd.__version__, 'numpy': np.__version__},
            'dependency_version_caveat': 'Host versions are audit environment; Docker image identity/runtime versions must be recorded before final independent evaluation.'}


def main():
    operational = integrity()  # stop before writing if protection failed
    results = json.loads((O12 / 'results.json').read_text(encoding='utf-8'))
    snapshot = ROOT / 'data/experimental/o12_lr_position/features_o12.parquet'
    manifest = json.loads((ROOT / 'data/experimental/o12_lr_position/manifest.json').read_text(encoding='utf-8'))
    if sha(snapshot) != manifest['sha256'].lower() or manifest['rows'] != 1900 or manifest['seasons'] != list(range(2019, 2024)):
        raise ValueError('o12_snapshot_manifest_mismatch')
    snapshot_frame = pd.read_parquet(snapshot)
    if len(snapshot_frame) != 1900 or snapshot_frame.match_id.duplicated().any() or set(snapshot_frame.season) != set(range(2019, 2024)):
        raise ValueError('o12_snapshot_rows_mismatch')
    baselines = verify_baselines(snapshot_frame)
    warnings = json.loads((O12 / 'convergence_warnings.json').read_text(encoding='utf-8'))
    if len(results) != 9 or warnings:
        raise ValueError('o12_incomplete_or_convergence_warnings')
    audit, dc = {}, {}
    for item in results:
        identifier = item['id']
        score, data = score_prediction(O12 / f'predictions_{identifier}.csv', item['mode'])
        verify_against_snapshot(data, snapshot_frame, item['mode'])
        if not np.isclose(score['accuracy'], item['accuracy']):
            raise ValueError(f'accuracy_mismatch:{identifier}')
        if not np.isclose(np.mean([fold['f1_macro'] for fold in item['folds']]), item['f1_macro']):
            raise ValueError(f'fold_f1_mismatch:{identifier}')
        for fold, actual in zip(item['folds'], score['folds']):
            if fold['year'] != actual['season'] or not np.isclose(fold['accuracy'], actual['accuracy']):
                raise ValueError(f'fold_accuracy_mismatch:{identifier}')
        audit[identifier] = score
        if item['mode'] == '1x2':
            dc[identifier] = double_chance(data)
    stored_dc = {item['id']: item for item in json.loads((O12 / 'results_double_chance.json').read_text(encoding='utf-8'))}
    if set(stored_dc) != set(dc):
        raise ValueError('double_chance_candidate_set_mismatch')
    for identifier, recalc in dc.items():
        stored = stored_dc[identifier]
        if stored['correct'] != recalc['correct'] or not np.isclose(stored['coverage_accuracy'], recalc['accuracy']):
            raise ValueError(f'double_chance_mismatch:{identifier}')
    historical_rows = None
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / 'auditoria_o12.json', {'results': audit, 'double_chance': dc, 'convergence_warnings': warnings})
    dump(OUT / 'baselines_verificados.json', baselines)
    dump(OUT / 'integridad_operativa.json', operational)
    historical_rows = historical()
    dump(OUT / 'finalistas_congelados.json', {mode: selected_procedure(mode, stage, identifier, audit) for mode, (stage, identifier) in SELECTED.items()})
    final_verification = {}
    for mode, (stage, identifier) in SELECTED.items():
        scored, data = score_prediction(RUNS[stage] / f'predictions_{identifier}.csv', '1x2' if mode == 'double_chance' else mode)
        final_verification[mode] = double_chance(data) if mode == 'double_chance' else scored
    dump(OUT / 'finalistas_verificados.json', final_verification)
    references = {}
    for stage, identifier in (('O7', '1x2_new'), ('O9', '1x2_o9_players')):
        references[f'{stage}:{identifier}'] = score_prediction(RUNS[stage] / f'predictions_{identifier}.csv', '1x2')[0]
    dump(OUT / 'referencias_verificadas.json', references)
    source_data = {name: sha(path) for name, path in {
        'o12_results': O12 / 'results.json', 'o12_manifest': ROOT / 'data/experimental/o12_lr_position/manifest.json',
        'o12_snapshot': ROOT / 'data/experimental/o12_lr_position/features_o12.parquet',
        'o11_results': RUNS['O11'] / 'results.json', 'o8_results': RUNS['O8'] / 'results.json'}.items()}
    dump(OUT / 'fuentes_sha256.json', source_data)
    examples = []
    names = {}
    for year in (2021, 2022, 2023):
        file = ROOT / f'data/raw/matches_{year}.json'
        if file.is_file():
            names.update({int(row['id']): row.get('name') for row in json.loads(file.read_text(encoding='utf-8')).get('data', [])})
    for mode, (stage, identifier) in SELECTED.items():
        if mode == 'double_chance':
            continue
        data = pd.read_csv(RUNS[stage] / f'predictions_{identifier}.csv')
        picks = pd.concat([data[data.actual == data.predicted].head(2), data[data.actual != data.predicted].head(2)])
        for row in picks.to_dict('records'):
            row.update({'mode': mode, 'source_stage': stage, 'match_name': names.get(int(row['match_id']), '')})
            examples.append(row)
    pd.DataFrame(examples).to_csv(OUT / 'ejemplos_reales.csv', index=False)
    curves = []
    for identifier, score in audit.items():
        for fold in score['folds']:
            curves.append({'stage': 'O12', 'candidate': identifier, **fold})
    final_verified = json.loads((OUT / 'finalistas_verificados.json').read_text(encoding='utf-8'))
    for mode, score in final_verified.items():
        for fold in score.get('folds', []):
            curves.append({'stage': SELECTED[mode][0], 'candidate': SELECTED[mode][1], 'mode': mode, **fold})
    pd.DataFrame(curves).to_csv(OUT / 'curvas_temporales.csv', index=False)
    write_acquisition()
    write_report(audit, dc, historical_rows, operational)
    write_future_protocol()
    dump(OUT / 'artefactos_sha256.json', {str(path.relative_to(ROOT)): sha(path) for path in sorted(OUT.iterdir()) if path.is_file() and path.name != 'artefactos_sha256.json'} | {str(Path('scripts/close_o12_experiment.py')): sha(ROOT / 'scripts/close_o12_experiment.py')})
    print(json.dumps({'closure': str(OUT), 'o12_candidates_verified': len(audit), 'operational_identical': operational['files'], 'historical_rows': len(historical_rows)}, ensure_ascii=False))


def write_report(audit, dc, history, operational):
    compact = sorted(((key, value) for key, value in audit.items()), key=lambda row: row[1]['accuracy'], reverse=True)
    finalists = json.loads((OUT / 'finalistas_congelados.json').read_text(encoding='utf-8'))
    lines = [
        '# Cierre experimental O12', '',
        '## Resumen ejecutivo', '',
        'No se alcanzó el objetivo 1X2 de 60%. Las temporadas 2021–2023 ya se consultaron en varias etapas; estos resultados son evidencia exploratoria, no una prueba independiente intacta. No se utilizó 2025.', '',
        f"O12: {len(audit)} candidatos, 1140 predicciones únicas por candidato y 100% de cobertura. {operational['files']}/16 archivos operativos idénticos antes, después y ahora. Sin advertencias de convergencia registradas.", '',
        '## Auditoría O12', '',
        '| Candidato | Accuracy | F1 macro global | Recall empate | Balanced accuracy | Log loss | Brier multiclase |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, item in compact:
        draw = item['per_class'].get('Empate', {}).get('recall')
        lines.append(f"| {name} | {item['accuracy']:.2%} | {item['f1_macro']:.2%} | {draw:.2%} | {item['balanced_accuracy']:.2%} | {item['log_loss']:.3f} | {item['brier_multiclass']:.3f} |" if draw is not None else f"| {name} | {item['accuracy']:.2%} | {item['f1_macro']:.2%} | — | {item['balanced_accuracy']:.2%} | {item['log_loss']:.3f} | {item['brier_multiclass']:.3f} |")
    lines += ['', 'F1 macro global se recalculó con las 1140 predicciones; el F1 del archivo original puede ser la media de tres F1 por corte. Las matrices y métricas por clase están en `auditoria_o12.json`.', '',
              '### Double Chance O12', '', '| Procedimiento 1X2 de origen | Aciertos | Cobertura |', '|---|---:|---:|']
    for name, item in dc.items():
        lines.append(f"| {name} | {item['correct']}/1140 | {item['accuracy']:.2%} |")
    lines += ['', 'El baseline constante 12 cubre 883/1140 (77.46%). Es una tarea distinta de 1X2 y no prueba rentabilidad.', '',
              '## Evolución histórica', '',
              'El archivo `historial_experimentos.csv` conserva los registros reportados de E0, primera fase, segunda fase, P1, O4-D, O5-FAST y O6–O12, incluyendo resultados negativos y la partición de cada etapa. La primera referencia reportada fue E0 51.84%. E4 alcanzó 53.16% en la validación 2024, una partición distinta de las tablas O4–O12. P1 disciplina obtuvo 54.74% como hallazgo exploratorio, no candidato seleccionado. O4-D incluyó D1 LR 53.07%, D2 LightGBM 50.53%, D3 LightGBM 52.19%, D4 LightGBM 51.40% y D5 RF 54.91%. O5-FAST/O6 exploraron además GaussianNB, árbol, KNN y LR. RF/LightGBM y otros clasificadores quedaron fuera de la restricción final del profesor. La LR estándar F0 obtuvo 53.07%, pero no era balanceada. La LR balanceada F0 obtuvo 47.28%.', '',
              'O7 introdujo grupos causales y logró 51.49% 1X2. O8 ensayó eficiencia/equilibrio; su Over compacto llegó a 55.26% y BTTS completo a 52.89%. O9 añadió agregados históricos de jugadores, con 47.52% F1 macro en 1X2. O10 probó reglas de decisión y temperatura usando predicciones internas fuera de muestra, sin mejora 1X2. O11 mantuvo 51.49% y produjo la mejor Double Chance dinámica, 900/1140 (78.95%). O12 probó posición y ponderación temporal, sin superar O11; la menor ventana reciente redujo la accuracy.', '',
              'No se implementó ni debe atribuirse a resultados: selección L1 secuencial de O12, calibración sigmoidal, Dixon-Coles optimizado, inferencia prepartido verificada de alineaciones del propio partido o un modelo operativo nuevo.', '',
              '## Selección congelada', '',
              'La elección principal 1X2 es O11 jugadores: 587/1140 (51.49%), F1 macro global 47.49%, recall de empates 26.46%, desviación temporal 1.43 puntos porcentuales y convergencia documentada. O7 tuvo igual accuracy con F1 global 46.71%; O9 jugadores obtuvo la mejor F1 global (47.60%) y mayor recall de empates (28.02%) pero 585/1140 (51.32%) accuracy. Las diferencias son pequeñas; O11 queda como candidato provisional por accuracy y mejor log loss/Brier, no como mejora concluyente. Double Chance adopta las probabilidades de O11 jugadores, 900/1140, frente a 883/1140 de siempre 12. Over/Under adopta O8 compacto y BTTS adopta O8 completo; ambos no superan la clase mayoritaria de entrenamiento.', '',
              'Los procedimientos, variables, reglas, hashes y política futura figuran en `finalistas_congelados.json`. En los cuatro finalistas, la misma configuración ganó los tres cortes; se congela ese conjunto exacto de hiperparámetros, sin repetir la búsqueda para 2025.', '',
              '## Evaluación independiente pendiente', '',
              'Se requiere autorización explícita antes de abrir 2025. Protocolo fijado: comprobar integridad de 380 partidos y del snapshot causal 2019–2024; ajustar el modelo con parámetros congelados y temporadas 2019–2024; usar historiales anteriores a 2025 congelados para todos los partidos de 2025; generar una sola vez predicciones completas. No ajustar umbrales, variables ni parámetros con etiquetas de 2025. Comparar accuracy, F1 macro, precision/recall por clase, matriz, log loss, Brier, cobertura y baselines entrenados hasta 2024. Si faltan variables en 2025, detener antes de consultar resultados. La construcción y validación del snapshot 2024/2025 sigue pendiente y no se ejecutó aquí.', '',
              '## Integridad, adquisición y límites', '',
              'Se conservaron todos los resultados anteriores y los 16 modelos operativos coinciden con los inventarios antes/después de O12. Esta comparación no demuestra la integridad histórica anterior a O5 de los diez archivos sin referencia antigua suficiente. El manifiesto O12 describe 1900 partidos de 2019–2023; las características de posición proceden de 39 757 registros de jugadores vinculados a alineaciones históricas. La cobertura de defensas por tackles/despejes fue nula; xG individual insuficiente. BALLDONTLIE aportó 5376 estadísticas de equipo, 105716 estadísticas de jugadores, 105715 alineaciones y 37483 eventos entre todas las temporadas descargadas. Para 2019 la cobertura por partido fue 288/380 (75.79%); en 2020–2023 fue 380/380 por endpoint, con los vacíos de campo documentados aparte. El CSV `adquisicion_cobertura.csv` desglosa las temporadas autorizadas. Las características del partido objetivo no entran en sus propios historiales. La capacidad de inferencia futura depende de la misma canalización causal y de cobertura confirmada.', '',
              'El archivo `ejemplos_reales.csv` contiene identificador, fecha, marcador, probabilidades, predicción y acierto; el nombre del encuentro se añade sólo cuando existe en el JSON original local. Accuracy = número de aciertos / número total de partidos, sin excluir empates.', '',
              '## Evidencias', '',
              '`auditoria_o12.json`, `historial_experimentos.csv`, `finalistas_congelados.json`, `finalistas_verificados.json`, `integridad_operativa.json`, `fuentes_sha256.json`, `artefactos_sha256.json`, `adquisicion_cobertura.csv`, `diccionario_variables.csv`, `curvas_temporales.csv`, `procedimiento_evaluacion_independiente.md` y `ejemplos_reales.csv` son los artefactos de este cierre. `scripts/close_o12_experiment.py` reproduce la auditoría desde las exportaciones individuales sin reentrenar.', ''
    ]
    lines += ['## Comparación con referencias simples', '',
              'La clase mayoritaria de 1X2, fijada con el entrenamiento de cada corte, acertó 522/1140 (45.79%). Para Over/Under acertó 651/1140 (57.11%) y para BTTS 620/1140 (54.39%). Los finalistas binarios O8 quedaron por debajo de esas referencias; se congelan como procedimientos experimentales, no como mejora demostrada.', '',
              'O11 jugadores acertó 587/1140 (51.49%) en 1X2, +5.70 puntos porcentuales sobre la clase mayoritaria y +4.21 puntos sobre la LR balanceada F0 (47.28%) en cortes 2021–2023. La referencia E4 53.16% corresponde a otra partición y no se resta de estas cifras.', '',
              'El F1 macro global de O11 jugadores, recalculado de sus 1140 predicciones, es 47.49%; el valor histórico 47.36% es promedio de los tres F1 por corte. Para O9 jugadores, el valor histórico 47.52% es promedio de cortes y no prueba independiente nueva.', '']
    (OUT / 'informe.md').write_text('\n'.join(lines), encoding='utf-8')


def write_acquisition():
    rows = []
    for endpoint in ('team_match_stats', 'player_match_stats', 'match_lineups', 'match_events'):
        source = ROOT / f'reports/goat_{endpoint}_coverage.json'
        report = json.loads(source.read_text(encoding='utf-8'))
        for season in range(2019, 2024):
            detail = report['per_season'].get(str(season), {})
            rows.append({'endpoint': endpoint, 'season': season, 'total_endpoint_records_all_seasons': report['total_records'],
                         'records': detail.get('records'), 'unique_matches_covered': detail.get('unique_matches_covered'),
                         'coverage_pct': detail.get('coverage_pct'), 'duplicate_records': detail.get('duplicate_records'),
                         'source': str(source.relative_to(ROOT))})
    pd.DataFrame(rows).to_csv(OUT / 'adquisicion_cobertura.csv', index=False)
    manifest = json.loads((ROOT / 'data/experimental/o12_lr_position/manifest.json').read_text(encoding='utf-8'))
    dictionary = [{'feature': name, 'family': 'O12 position rolling', 'coverage_2019_2023': manifest['coverage'].get(name),
                   'causal_rule': manifest['causal']} for name in manifest['coverage']]
    for feature in json.loads((RUNS['O11'] / 'results.json').read_text(encoding='utf-8'))[1]['features']:
        dictionary.append({'feature': feature, 'family': 'O11 player reference', 'coverage_2019_2023': None,
                           'causal_rule': 'historical team/player values before target match; source builder must be verified before independent evaluation'})
    for item in json.loads((OUT / 'finalistas_congelados.json').read_text(encoding='utf-8')).values():
        for feature in item['features']:
            dictionary.append({'feature': feature, 'family': f"selected {item['stage']} {item['mode']}", 'coverage_2019_2023': None,
                               'causal_rule': 'pre-target historical values; verify with frozen builder before independent evaluation'})
    pd.DataFrame(dictionary).drop_duplicates('feature').to_csv(OUT / 'diccionario_variables.csv', index=False)


def write_future_protocol():
    lines = [
        '# Protocolo congelado para evaluación independiente futura', '',
        'Estado: preparado; **no ejecutado**. Requiere autorización explícita para abrir 2025.', '',
        '1. Comprobar de nuevo los 16 hashes operativos y los hashes de código, snapshots y manifiestos congelados. Si difieren, detener.',
        '2. Construir y auditar un snapshot causal con partidos 2019–2024, sin usar 2024 para elegir variables, modelos ni hiperparámetros. Verificar 380 partidos por temporada, identificadores únicos, cobertura y ausencia de información del partido objetivo en sus características.',
        '3. Construir los 380 registros de inferencia 2025 con historiales congelados al cierre de 2024. No actualizar esos historiales con goles, eventos, alineaciones o estadísticas de 2025. Verificar que todas las variables de los cuatro procedimientos están disponibles o imputables conforme al entrenamiento.',
        '4. Ajustar cada LogisticRegression(class_weight="balanced") con temporadas 2019–2024 y los hiperparámetros exactos de `finalistas_congelados.json`. Ajustar imputación y escalamiento únicamente con el entrenamiento. No repetir una búsqueda usando 2024/2025.',
        '5. Tras autorización, producir una sola vez 380 predicciones 2025 por modalidad. Double Chance deriva de las probabilidades 1X2 del mismo modelo; aplicar la regla fija documentada. Conservar todas las predicciones, incluidos empates y partidos difíciles.',
        '6. Abrir las etiquetas de 2025 únicamente después de persistir predicciones, hashes, versiones de Docker y configuración. Calcular accuracy, F1 macro, balanced accuracy, precisión y recall por clase, matriz de confusión, log loss, Brier, cobertura y métricas por temporada; comparar con baselines fijados del entrenamiento 2019–2024.',
        '7. No modificar configuración ni volver a evaluar la misma temporada como si siguiera intacta. Si falla la integridad, cobertura o causalidad, informar el bloqueo sin consultar etiquetas.', '',
        'Criterios descriptivos fijados: 1X2 >=60% accuracy deseada, F1 macro >=50%, recall de cada clase >=20%, cobertura 100% y desviación entre cortes <=6 puntos porcentuales. Son objetivos, no umbrales para excluir partidos ni justificar ajustes posteriores. Double Chance, Over/Under y BTTS se reportan por separado; los dos últimos no superaron su baseline de mayoría en desarrollo.', '',
        'Política de selección: un procedimiento congelado por modalidad. O11 jugadores para 1X2 y su Double Chance; O8 compacto para Over/Under; O8 completo para BTTS. No hay promoción automática de modelos operativos.', ''
    ]
    (OUT / 'procedimiento_evaluacion_independiente.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'ejemplo_didactico.md').write_text('# Ejemplo didáctico, no partido real\n\nSi un clasificador acierta 3 de 5 partidos, accuracy = 3/5 = 60%. En los experimentos se utilizan todos los 1140 partidos; `ejemplos_reales.csv` contiene muestras verificables. Double Chance acierta cuando el resultado real pertenece a la pareja elegida y no equivale a predecir exactamente 1X2.\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true', help='Create independent closure artifacts; never trains or opens 2025')
    args = parser.parse_args()
    if not args.audit:
        parser.error('pass --audit')
    main()
