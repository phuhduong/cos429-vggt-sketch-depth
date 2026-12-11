"""Stateless per-optimizer-update schedules, reproducible across checkpoint resume."""
import math


def learning_rate(peak, update, total, schedule='constant', warmup_fraction=.05, floor=1e-8):
    if schedule == 'constant':
        return peak
    if schedule != 'warmup_cosine':
        raise ValueError('Unknown learning-rate schedule')
    if not 0 < warmup_fraction < 1 or not 0 <= floor <= peak:
        raise ValueError('Invalid warmup or floor')
    if total < 4 or not 0 <= update < total:
        raise ValueError('Invalid schedule horizon/update')
    warmup = max(2, min(total-2, round(total*warmup_fraction)))
    if update < warmup:
        return floor+(peak-floor)*update/(warmup-1)
    progress = (update-warmup)/(total-warmup-1)
    return floor+(peak-floor)*.5*(1+math.cos(math.pi*progress))
