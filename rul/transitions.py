"""Transitions for the predictive maintenance RUL notebook."""

from __future__ import annotations

from collections import defaultdict

def get_state_blocks(y_vals, x_vals):
    blocks = []
    current = y_vals[0]
    start = x_vals[0]
    for i in range(1, len(y_vals)):
        if y_vals[i] != current:
            blocks.append((current, start, x_vals[i]))
            start = x_vals[i]
            current = y_vals[i]
    blocks.append((current, start, x_vals[-1]))
    return blocks


def get_transitions(preds, min_gap=3):
    transitions = []
    last_idx = -min_gap
    for i in range(1, len(preds)):
        if preds[i] != preds[i - 1] and i - last_idx >= min_gap:
            transitions.append((i, preds[i - 1], preds[i]))
            last_idx = i
    return transitions


def transition_deltas(true_seq, pred_seq, offset_range):
    """
    Compute transition deltas for each predicted transition vs true transition.
    Returns a dict with average deltas for each transition type (0→1 and 1→2).
    """

    def find_first_transition(seq, from_state, to_state):
        for i in range(1, len(seq)):
            if seq[i - 1] == from_state and seq[i] == to_state:
                return i
        return None
    results = defaultdict(list)
    for from_state, to_state in [(0, 1), (1, 2)]:
        true_idx = find_first_transition(true_seq, from_state, to_state)
        pred_idx = find_first_transition(pred_seq, from_state, to_state)
        if true_idx is not None and pred_idx is not None:
            delta = offset_range[pred_idx] - offset_range[true_idx]
            results[f'{from_state}→{to_state}'].append(delta)
    return results


def shade_regions(ax, x, states, level, color, alpha):
    in_block = False
    for i in range(len(states)):
        if states[i] == level and (not in_block):
            start = i
            in_block = True
        elif states[i] != level and in_block:
            end = i
            ax.axvspan(start, end, color=color, alpha=alpha)
            in_block = False
    if in_block:
        ax.axvspan(start, len(states) - 1, color=color, alpha=alpha)
