"""Integrity checks for V15 benchmark results and resumable evaluation."""

import math

from . import MC_NORMALIZED


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _accuracy(row, n, key, correct):
    right = row.get(correct)
    return (type(right) is int and 0 <= right <= n and _number(row.get(key))
            and abs(row[key] - right / n) <= 5.1e-6)


def valid_metrics(benchmarks, counts):
    if not isinstance(benchmarks, dict) or benchmarks.keys() != counts.keys():
        return False
    for name, n in counts.items():
        row = benchmarks[name]
        if not isinstance(row, dict):
            return False
        if name == 'wikitext103':
            if not (_number(row.get('nll')) and _number(row.get('ppl')) and row['ppl'] > 0.
                    and type(row.get('tokens')) is int and row['tokens'] > 0):
                return False
            continue
        if type(n) is not int or n <= 0 or row.get('total') != n:
            return False
        if name in MC_NORMALIZED:
            if not (_accuracy(row, n, 'acc', 'correct_raw') and _accuracy(row, n, 'acc_norm', 'correct_norm')):
                return False
        elif not _accuracy(row, n, 'acc', 'correct'):
            return False
        if name == 'boolq':
            yes, no = row.get('yes_total'), row.get('no_total')
            if not (type(yes) is type(no) is int and yes > 0 and no > 0 and yes + no == n
                    and _accuracy(row, yes, 'yes_acc', 'yes_correct') and _accuracy(row, no, 'no_acc', 'no_correct')
                    and row['correct'] == row['yes_correct'] + row['no_correct']
                    and _number(row.get('balanced_acc')) and abs(
                        row['balanced_acc'] - .5 * (row['yes_correct'] / yes + row['no_correct'] / no)) <= 1e-5
                    and _number(row.get('pred_yes_rate')) and 0. <= row['pred_yes_rate'] <= 1.):
                return False
        if name == 'lambada' and not (_number(row.get('word_nll')) and _number(row.get('word_ppl'))
                                      and row['word_ppl'] > 0.):
            return False
    return True
