from __future__ import annotations


def plan_chunks(unit_lengths: list[int], budget: int) -> list[tuple[int, int]]:
    """Group consecutive units into [start, end) windows.

    Each unit costs its token count plus one separator. A window holds as many
    units as fit in the budget. A unit that alone exceeds the budget still gets
    its own window, so callers must cap unit length below the budget.
    """
    if budget < 2:
        raise ValueError("budget must leave room for a token and a separator")
    chunks: list[tuple[int, int]] = []
    start = 0
    used = 0
    for index, length in enumerate(unit_lengths):
        if length < 0:
            raise ValueError("unit length cannot be negative")
        cost = length + 1
        if index > start and used + cost > budget:
            chunks.append((start, index))
            start = index
            used = 0
        used += cost
    if start < len(unit_lengths):
        chunks.append((start, len(unit_lengths)))
    return chunks


def build_chunk(unit_ids: list[list[int]], cls_id: int, sep_id: int) -> tuple[list[int], list[int]]:
    """Return the token ids of one window and the separator position closing each unit."""
    ids = [cls_id]
    positions: list[int] = []
    for unit in unit_ids:
        ids.extend(unit)
        ids.append(sep_id)
        positions.append(len(ids) - 1)
    return ids, positions


def encode_paper(
    unit_ids: list[list[int]], max_length: int, cls_id: int, sep_id: int
) -> list[tuple[int, list[int], list[int]]]:
    """Windows for one abstract as (first unit index, token ids, separator positions)."""
    budget = max_length - 1
    windows = []
    for start, end in plan_chunks([len(unit) for unit in unit_ids], budget):
        ids, positions = build_chunk(unit_ids[start:end], cls_id, sep_id)
        if len(ids) > max_length:
            raise ValueError("a unit is longer than the window; cap unit tokens first")
        windows.append((start, ids, positions))
    return windows
