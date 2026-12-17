"""Live settings sweep for any game (no input sent): writes each settings
variant, waits, samples split-stats.json. Usage: python live-sweep.py plan.json [settle] [measure]"""
import json, sys, time, statistics, os
plan = json.load(open(sys.argv[1]))
settle = float(sys.argv[2]) if len(sys.argv) > 2 else 4
measure = float(sys.argv[3]) if len(sys.argv) > 3 else 8
root = os.path.join(os.path.dirname(__file__), '..', '..')
cfg = os.path.join(root, 'target', 'release', 'unison-settings.json')
stats = os.path.join(root, 'target', 'live', 'split-stats.json')
base = plan.get('base', {})
rows = []
for v in plan['variants']:
    s = dict(base); s.update(v['settings'])
    open(cfg, 'w').write(json.dumps(s))
    time.sleep(settle)
    samples, last = [], None
    t_end = time.time() + measure
    while time.time() < t_end:
        try:
            d = json.load(open(stats))
            if d.get('t') != last:
                last = d.get('t'); samples.append(d)
        except Exception:
            pass
        time.sleep(0.25)
    def med(k):
        xs = [x[k] for x in samples if isinstance(x.get(k), (int, float))]
        return round(statistics.median(xs), 2) if xs else None
    r = {'name': v['name'], 'fps': med('fps'), 'late_ms': med('late_ms'), 'exch_ms': med('exchange_ms'), 'band%': (med('frac') or 0) * 100, 'psnr': med('psnr'), 'n': len(samples)}
    rows.append(r); print(r, flush=True)
json.dump(rows, open(sys.argv[1].replace('.json', '-result.json'), 'w'), indent=1)
