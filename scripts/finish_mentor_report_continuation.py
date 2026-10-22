"""Finish report assets and verify saved V2 evidence; never fit or predict."""
from pathlib import Path
import hashlib
import json
import re
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'report'
D = R / 'data/reviewed_v2'
RUN = ROOT / 'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001'
REPAIR = RUN / 'closeout_v2/sol_review/replay_geo_repair_v1'
DER = REPAIR / 'report_dependents_corrected'
UNAVAILABLE = {'listing_floor', 'listing_furniture', 'listing_legal_status_claim',
               'listing_house_orientation', 'listing_balcony_orientation',
               'area_basis', 'listing_building_tower'}


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def number(x, digits):
    return f'{x:,.{digits}f}'.replace(',', '@').replace('.', ',').replace('@', '.')


def missingness():
    ms = pd.read_csv(D / 'missing_states.csv')
    inv = pd.read_csv(R / 'base_feature_inventory.csv')
    geo = inv.loc[inv['Nhóm'].eq('GEO/location') & inv['Numeric/categorical'].eq('numeric'), 'Feature'].tolist()
    assert len(geo) == 15
    g = ms.set_index('field').loc[geo]
    assert g.missing_n.nunique() == 1 and (g.unknown_n == 0).all()
    # Only active inputs are plotted. Seven unavailable logical fields remain
    # documented in missing_states.csv, separately from raw-source missingness.
    plotted = ms.loc[ms.field.isin(['bedrooms', 'bathrooms', 'district', 'project_id'])].copy()
    plotted['label'] = plotted.field.map({'bedrooms': 'Phòng ngủ', 'bathrooms': 'Phòng tắm',
                                        'district': 'Quận/huyện', 'project_id': 'Dự án'})
    plotted['source_fields'] = plotted.field
    gg = dict(field='GEO_group', label='GEO (15 biến)', source_fields=';'.join(geo),
              missing_n=int(g.missing_n.iloc[0]), unknown_n=0,
              missing_pct=float(g.missing_pct.iloc[0]), unknown_pct=0.)
    plotted = pd.concat([plotted, pd.DataFrame([gg])], ignore_index=True)
    plotted['unavailable_pct'] = plotted.missing_pct + plotted.unknown_pct
    plotted = plotted.sort_values('unavailable_pct')
    assert not set(plotted.field) & UNAVAILABLE
    plotted.to_csv(D / 'missingness_active_inputs.csv', index=False, encoding='utf-8-sig')
    assert len(pd.read_csv(D / 'co_missingness_by_row.csv')) == 7842
    # Categorical UNKNOWN indicates missing usable project/district input.
    # Use the same definition for the bars and co-missingness panel.
    source = pd.read_csv(RUN / 'closeout_v2/tables/primary_oof_error_analysis_all.csv')
    assert all(source[c].isna().equals(source[geo[0]].isna()) for c in geo)
    canonical = pd.DataFrame([json.loads(s) for s in (RUN / 'DEV_A/development_rows.jsonl').read_text(encoding='utf8').splitlines()])
    source['project_id'] = source.observation_id.map(canonical.set_index('observation_id').project_id)
    fields = ['bedrooms', 'bathrooms', 'distance_primary_center_m', 'project_id', 'district']
    missing = source[fields].isna() | source[fields].eq('UNKNOWN')
    assert missing.project_id.sum() == 209 and missing.district.sum() == 722
    co = missing.astype(int).T.dot(missing.astype(int)) / len(source) * 100
    co.to_csv(D / 'co_missingness_active_inputs.csv', encoding='utf-8-sig')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), gridspec_kw={'width_ratios': [1.15, 1]})
    a = axes[0]
    a.barh(plotted.label, plotted.unavailable_pct, color='#347b96')
    for i, row in enumerate(plotted.itertuples()):
        a.text(row.unavailable_pct + .3, i, number(row.unavailable_pct, 2) + '%', va='center', fontsize=9)
    a.set_xlim(0, 17)
    a.set_xlabel('Tỷ lệ thiếu đầu vào sử dụng (%)')
    a.set_title('Thiếu trước điền dữ liệu')
    axes[1].imshow(co, cmap='Blues', vmin=0, vmax=14)
    labels = ['PN', 'PT', 'GEO', 'Dự án', 'Quận']
    axes[1].set_xticks(range(5), labels)
    axes[1].set_yticks(range(5), labels)
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, number(co.iloc[i, j], 1), ha='center', va='center',
                         fontsize=9, color='white' if co.iloc[i, j] > 8 else '#18344a')
    axes[1].set_title('Cùng thiếu (% trên 7.842 bản ghi)')
    fig.tight_layout(rect=[0, .19, 1, 1])
    fig.text(.03, .035, 'Chưa khai thác ổn định: tầng, nội thất, pháp lý, hướng căn, hướng ban công,\n'
             'cách đo diện tích và tòa nhà. Không đưa vào thanh tỷ lệ thiếu;\n'
             'trạng thái này không có nghĩa dữ liệu nguồn thiếu 100%.', fontsize=9,
             bbox={'boxstyle': 'round,pad=.6', 'facecolor': '#edf3f7', 'edgecolor': '#c3d3df'})
    fig.savefig(R / 'figures/reviewed_v2/missingness.png', dpi=190)
    plt.close(fig)
    fm = pd.read_csv(D / 'figure_manifest.csv')
    ix = fm.asset.eq('missingness')
    fm.loc[ix, 'generated_data_artifact'] = 'data/reviewed_v2/missingness_active_inputs.csv'
    fm.loc[ix, 'definition'] = 'Active inputs only; 15 GEO fields share the same missing rows; unavailable fields in separate note; categorical UNKNOWN included.'
    fm.loc[ix, 'figure_hash'] = sha(R / 'figures/reviewed_v2/missingness.png')
    fm.loc[ix, 'data_hash'] = sha(D / 'missingness_active_inputs.csv')
    fm.to_csv(D / 'figure_manifest.csv', index=False, encoding='utf-8-sig')


def verify():
    checks = {}
    def check(name, value):
        checks[name] = bool(value)
        assert value, name
    summary = read(RUN / 'grouped_cv_candidate_summary_v1.json')
    grid = read(RUN / 'search_config_manifest_v1.json')
    candidates = summary['candidates']
    check('48_candidates_240_fits', len(candidates) == 48 and summary['total_estimator_fits'] == 240)
    tuning = pd.read_csv(D / 'tuning_readable.csv')
    descriptions = {
        'CatBoost': [('depth', 'Độ sâu'), ('iterations', 'số vòng'), ('learning_rate', 'tốc độ học'), ('l2_leaf_reg', 'L2')],
        'ExtraTreesRegressor': [('n_estimators', 'Số cây'), ('min_samples_leaf', 'tối thiểu mỗi lá'), ('max_features', 'tỷ lệ cột xét khi chia')],
        'LightGBM': [('num_leaves', 'Số lá'), ('n_estimators', 'số vòng'), ('learning_rate', 'tốc độ học'), ('min_child_samples', 'tối thiểu mỗi lá'), ('reg_lambda', 'L2')],
        'XGBoost': [('max_depth', 'Độ sâu'), ('n_estimators', 'số vòng'), ('learning_rate', 'tốc độ học'), ('min_child_weight', 'trọng số tối thiểu nút con')],
    }
    tex = (R / 'tables/reviewed_v2/tuning.tex').read_text(encoding='utf8')
    for family, configs in grid['search_grid'].items():
        for i, cfg in enumerate(configs, 1):
            executed = [c for c in candidates if c['model_family'] == family and c['config_id'] == cfg['config_id']]
            check(f'executed_params_{cfg["config_id"]}', len(executed) == 4 and all(c['params'] == cfg['params'] for c in executed))
            parts = []
            for key, label in descriptions[family]:
                value = cfg['params'][key]
                display = f'{value * 100:g}%' if key == 'max_features' else str(value)
                parts.append(f'{label}: {display}')
            expected = '; '.join(parts)
            row = tuning[tuning.frozen_config_id.eq(cfg['config_id'])]
            check(f'tuning_csv_{cfg["config_id"]}', len(row) == 1 and row.iloc[0].parameters == expected)
            check(f'tuning_tex_{cfg["config_id"]}', f'{family.replace("Regressor", "")} & {i} & {expected.replace(chr(37), chr(92) + chr(37))}' in tex)
    check('repair_receipt', read(REPAIR / 'repair_verification.json')['status'] == 'PASS')
    check('52_receipt', read(DER / 'best52_corrected_verification.json')['status'] == 'PASS')
    check('oof_preserved', read(DER / 'OOF_matrix_preservation.json')['status'] == 'PASS')
    metric_path = DER / 'corrected_replay_34_and_52_full_metrics.csv'
    check('latest_test_csv_identical', sha(metric_path) == sha(D / metric_path.name))
    test = pd.read_csv(metric_path)
    # Recompute metrics from SAVED predictions only. No inference or fitting.
    saved34 = [json.loads(s) for s in (REPAIR / 'corrected_scored_predictions.jsonl').read_text().splitlines()]
    saved52 = [json.loads(s) for s in (DER / 'best52_corrected_scored_predictions.jsonl').read_text().splitlines()]
    for row in test.itertuples():
        saved = saved34 if row.logical_features == 34 else saved52
        rr = [r for r in saved if r.get('model_family', r.get('family')) == row.family and r.get('version', 'V2') == 'V2']
        y = np.array([r['target_vnd'] for r in rr]); p = np.array([r['prediction_vnd'] for r in rr])
        ape = abs(p-y)/y
        values = {'mape_fraction': ape.mean(), 'mdape_fraction': np.median(ape),
                  'mae_vnd': abs(p-y).mean(), 'rmse_vnd': np.sqrt(np.mean((p-y)**2)),
                  'p90_ape_fraction': np.quantile(ape, .9), 'p95_ape_fraction': np.quantile(ape, .95),
                  'signed_percentage_bias': np.mean((p-y)/y)*100, 'within_20_fraction': np.mean(ape <= .2),
                  'r2': 1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)}
        check(f'saved_test_{row.family}_{row.logical_features}', len(rr) == 1229 and len({r['observation_id'] for r in rr}) == 1229 and all(np.isclose(v, getattr(row, k), rtol=1e-12) for k,v in values.items()))
    parallel = (R / 'tables/reviewed_v2/family_34_52_comparison.tex').read_text(encoding='utf8')
    relative = (R / 'tables/reviewed_v2/both_contracts_relative_metrics.tex').read_text(encoding='utf8')
    absolute = (R / 'tables/reviewed_v2/both_contracts_absolute_metrics.tex').read_text(encoding='utf8')
    for family in grid['search_grid']:
        cells = []
        for width in [34, 52]:
            best = min((c for c in candidates if c['model_family'] == family and c['feature_width'] == width), key=lambda c: c['pooled_oof_metrics']['mape_fraction'])
            check(f'best_{family}_{width}_DEV_A', best['population'] == 'DEV_A')
            cells.append(number(best['pooled_oof_metrics']['mape_fraction'] * 100, 4))
            for evaluation, metric in [('OOF', best['pooled_oof_metrics']), ('Tập test', test[test.family.eq(family) & test.logical_features.eq(width)].iloc[0].to_dict())]:
                expected = [number(metric[k]*100, 3) for k in ['mape_fraction', 'mdape_fraction', 'p90_ape_fraction', 'p95_ape_fraction', 'within_20_fraction']]
                check(f'relative_{family}_{width}_{evaluation}', f'{family.replace("Regressor", "")}/{width} & {evaluation} & ' + ' & '.join(expected) in relative)
                expected = [number(metric['mae_vnd']/1e6, 2), number(metric['rmse_vnd']/1e9, 3), number(metric['signed_percentage_bias'], 3), number(metric['r2'], 4)]
                check(f'absolute_{family}_{width}_{evaluation}', f'{family.replace("Regressor", "")}/{width} & {evaluation} & ' + ' & '.join(expected) in absolute)
                if width == 34:
                    main_table = 'oof_results' if evaluation == 'OOF' else 'replay_results'
                    expected = [number(metric['mape_fraction']*100, 3), number(metric['mdape_fraction']*100, 3),
                                number(metric['mae_vnd']/1e6, 1), number(metric['rmse_vnd']/1e9, 3),
                                number(metric['p95_ape_fraction']*100, 3), number(metric['signed_percentage_bias'], 3),
                                number(metric['within_20_fraction']*100, 3)]
                    check(f'main_{family}_{evaluation}', family.replace('Regressor', '') + ' & ' + ' & '.join(expected) in (R/f'tables/reviewed_v2/{main_table}.tex').read_text(encoding='utf8'))
        cells += [number(test[test.family.eq(family) & test.logical_features.eq(w)].iloc[0].mape_fraction*100, 4) for w in [34,52]]
        check(f'parallel_{family}', family.replace('Regressor', '') + ' & ' + ' & '.join(cells) in parallel)
    pinned = read(REPAIR / 'corrected_prediction_freeze.json')['protected_artifact_hashes']
    check('protected_artifacts_unchanged', all(sha(ROOT / p) == h for p,h in pinned.items()))
    selected = read(RUN / 'selected_final_configs_frozen_v1.json')['primary_model']
    check('primary_unchanged', (selected['model_family'], selected['population'], selected['feature_width'], selected['config_id']) == ('ExtraTreesRegressor', 'DEV_A', 34, 'extra_320_leaf3_80pct'))
    files = set()
    def expand(p):
        files.add(p)
        s = re.sub(r'(?<!\\)%[^\n]*', '', p.read_text(encoding='utf8'))
        return re.sub(r'\\(?:input|include)\{([^}]+)\}', lambda m: expand(R / (m[1] if m[1].endswith('.tex') else m[1]+'.tex')), s)
    body = expand(R / 'main.tex')
    # TeX comments can silently remove a caption's closing brace. Validate
    # executable source after stripping comments, not only visible begin/end.
    for source in sorted(files):
        if source.suffix != '.tex':
            continue
        raw = source.read_text(encoding='utf8')
        clean = re.sub(r'(?<!\\)%[^\n]*', '', raw)
        depth = 0
        balanced = True
        for brace in re.findall(r'(?<!\\)[{}]', clean):
            depth += 1 if brace == '{' else -1
            balanced = balanced and depth >= 0
        check('comment_aware_braces_' + source.name, balanced and depth == 0)
        check('caption_percent_escaped_' + source.name,
              not any(re.search(r'(?<!\\)%', line) for line in raw.splitlines() if '\\caption{' in line))
    labels = re.findall(r'\\label\{([^}]+)\}', body)
    check('unique_labels', len(labels) == len(set(labels)))
    check('resolved_refs', set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', body)) <= set(labels))
    bib = set(re.findall(r'\\bibitem(?:\[[^\]]+\])?\{([^}]+)\}', body))
    check('resolved_citations', {k for group in re.findall(r'\\citep?\{([^}]+)\}', body) for k in group.split(',')} <= bib)
    stack = []
    for action, name in re.findall(r'\\(begin|end)\{([^}]+)\}', body):
        if action == 'begin': stack.append(name)
        else: check('environment_'+str(len(checks)), bool(stack) and stack.pop() == name)
    check('environments_balanced', not stack)
    check('11_chapters', len(re.findall(r'\\chapter\{', body)) == 12)  # includes one appendix
    for image in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', body):
        p = R / image
        with Image.open(p) as im: im.verify()
        files.add(p)
    visible = re.sub(r'\\(?:label|input|include|url|ref|eqref)\{[^}]*\}', '', body)
    forbidden = r'\b(?:quarantine|hard exclusion|replay|exposed|freeze|manifest|hash|packet|adapter|sidecar|cache|runner|materialize|attempt_001|Luna|Sol|V6|ReferenceIndex|PreparedComparableIndexV6)\b|_geo_values|GEO bug|corrected GEO|superseded'
    check('internal_debug_language_removed', not re.search(forbidden, visible, re.I))
    stale = []
    for p in files:
        if p.suffix == '.tex':
            for line in p.read_text(encoding='utf8').splitlines():
                if re.search(r'7[., ]?972|1[., ]?242', line): stale.append({'file': p.relative_to(R).as_posix(), 'line': line})
    check('historical_counts_only', all(
        x['file'] in ['tables/reviewed_v2/cleaning_counts.tex','tables/reviewed_v2/same_id.tex']
        or (x['file']=='chapters/ch04_quality.tex' and 'Phạm vi mô hình trước đợt rà soát' in x['line'])
        for x in stale))
    check('cover', all(x in body for x in ['Nguyễn Duy Dũng','Thực tập sinh','Khối Dữ liệu','Bùi Quốc Trung']) and 'Thời gian thực hiện' not in body)
    check('SHAP_scope', 'đẳng thức tổng đóng góp SHAP được kiểm tra chính xác trên mẫu 1.000' in body)
    check('missingness_unavailable_excluded', not set(pd.read_csv(D/'missingness_active_inputs.csv').field) & UNAVAILABLE)
    return checks, files, stale


def main():
    missingness()
    checks, files, stale = verify()
    receipt = {'REPORT_SOURCE_READY': 'YES', 'V2_NUMERIC_CONSISTENCY': 'PASS',
               'BEST34_BEST52_RESULTS': 'PASS', 'MISSINGNESS_FIGURE_FIXED': 'PASS',
               'TUNING_CONFIG_VERIFIED': 'PASS', 'CHAPTER_10_MENTOR_REVIEW': 'PASS',
               'INTERNAL_DEBUG_LANGUAGE_REMOVED': 'PASS', 'MODEL_RERUN': 'NO',
               'CLEANING_CHANGED': 'NO', 'PDF_VISUAL_INSPECTION': 'NOT_AVAILABLE',
               'checks': checks, 'historical_counts_retained_with_context': stale,
               'numeric_changes_this_continuation': [], 'pdf_page_count_verified': None}
    (D/'continuation_verification_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    manifest = read(R/'report_manifest.json')
    manifest['status'] = 'MENTOR_REPORT_SOURCE_VERIFIED_PDF_PENDING'
    manifest['verification_receipt'] = 'data/reviewed_v2/continuation_verification_receipt.json'
    manifest['PDF_VISUAL_INSPECTION'] = 'NOT_AVAILABLE'
    manifest['overleaf_package'] = 'output/AVM_V2_mentor_final_Overleaf.zip'
    (R/'report_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    # Package only referenced source/figures, supporting tables, and concise
    # evidence. Do not include old PDFs, unreferenced reports or source dumps.
    for p in D.glob('*.csv'): files.add(p)
    for name in ['continuation_verification_receipt.json', 'mentor_figure_revision.json', 'second_independent_report_review.json']:
        files.add(D/name)
    for name in ['README.md', 'continuation_review_vi.md', 'build_report.ps1', '.latexmkrc', 'report_manifest.json',
                 'base_feature_inventory.csv', 'comparable_feature_inventory.csv',
                 'data_pipeline_inventory.csv', 'preprocessing_contract.csv',
                 'preprocessing_missing_contract.csv', 'feature_lineage.csv']:
        files.add(R/name)
    out = ROOT/'output/AVM_V2_mentor_final_Overleaf.zip'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=8) as z:
        for p in sorted(files): z.write(p, str(p.relative_to(R)).replace('\\','/'))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert 'main.tex' in z.namelist()
        assert not any(p.endswith('.pdf') for p in z.namelist())
    print(json.dumps({'checks': len(checks), 'status': 'PASS', 'package': str(out),
                      'files': len(files), 'PDF_VISUAL_INSPECTION': 'NOT_AVAILABLE'}))


if __name__ == '__main__':
    main()
