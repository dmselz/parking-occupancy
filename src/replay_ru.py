"""Recompute the Russian evaluations from tabular predictions, without ML libraries."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / 'results'
RU = ROOT / 'labels04/run20261218-214334'
CONTROL = ROOT / 'mask06/run20261218-220726'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise SystemExit('Run without -O for validation')
    weights = json.loads((ROOT / 'runs/frozen.json').read_text())
    assert len(weights) == 9
    counts = defaultdict(Counter)
    seen = {}
    votes = Counter()
    for row in read(ROOT / 'ru_predictions.csv'):
        series, method = row['series'], row['method']
        pair = row['frame_sha256'], row['space_id']
        label = int(row['label'])
        assert label in (0, 1) and (pair, method) not in seen
        seen[pair, method] = series, label
        if series.startswith('control_'):
            groups = [series.removeprefix('control_'), 'all']
        else:
            assert method == 'box'
            groups = [series]
        errors = 0
        for key, info in weights.items():
            p = float(row[key])
            assert 0 <= p <= 1
            pred = int(p >= info['threshold'])
            errors += pred != label
            for group in groups:
                counts[group, method, key][2 * label + pred] += 1
        if series not in ('val', 'control_summer', 'control_december'):
            votes[errors] += 1
    assert len(seen) == 10584
    for (pair, method), (series, label) in seen.items():
        if series.startswith('control_'):
            assert seen[pair, 'box'] == seen[pair, 'mask'] == (series, label)
    assert (sum(votes.values()), votes[0], votes[9]) == (4056, 3257, 61)
    scores = defaultdict(list)
    for folder in (RU, CONTROL):
        for r in read(folder / 'scores.csv'):
            group = r.get('group') or r['split']
            method = r.get('method', 'box')
            key = r['model'] + '-' + r['seed']
            bins = counts.pop((group, method, key))
            tn, fp, fn, tp = [bins[i] for i in range(4)]
            assert [tn, fp, fn, tp] == [int(r[k]) for k in ('tn','fp','fn','tp')]
            f1 = tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn)
            assert math.isclose(f1, float(r['macro_f1']), abs_tol=1e-12)
            scores[group, method, r['model']].append(f1)
        for r in read(folder / 'summary.csv'):
            group = r.get('group') or r['split']
            method = r.get('method', 'box')
            values = scores[group, method, r['model']]
            assert len(values) == 3 and abs(mean(values)-float(r['macro_f1'])) < 1e-10
    assert not counts
    for group in ('summer_test','winter_test','sokolniki','perovo','all'):
        for method in (('box','mask') if group == 'all' else ('box',)):
            print(group, method, *(f'{m}={mean(scores[group,method,m]):.2%}' for m in ('v3','v4','tiny')))
    print(len(seen)*len(weights), 'predictions OK')


if __name__ == '__main__':
    main()
