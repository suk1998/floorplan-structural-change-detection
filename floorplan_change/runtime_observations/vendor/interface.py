"""Unchanged existing algorithm functions; no source observations bundled."""
def kind(obj):
    return 'FRAME' if obj['kind'] == 'PARALLEL_FRAME_PANEL_COMPOSITION' else 'RADIAL'

def interface(obj, cores, p, h):
    if kind(obj) == 'FRAME':
        c = cores[obj['core_id']]
        u = np.array(c['axis'])
        n = np.array(c['normal'])
        lo, hi = (c['lo'], c['hi'])
        a, b = c['normal_limits']
        scale = c['length']
        offset = h * p['rules']['door_reference']['numerical_clearance_to_label_height'] * 2.5
        mid = u * ((lo + hi) / 2) + n * ((a + b) / 2)
        faces = [u * ((lo + hi) / 2) + n * (a - offset), u * ((lo + hi) / 2) + n * (b + offset)]
        station_points = []
        for side in (0, 1):
            station_points.append([(u * (lo + (hi - lo) * f) + n * ((a, b)[side] + (-1, 1)[side] * offset)).tolist() for f in p['rules']['side_reference']['station_fractions']])
        return {'axis': u, 'normal': n, 'mid': mid, 'scale': scale, 'limits': [lo, hi], 'normal_limits': [a, b], 'anchors': [v.tolist() for v in faces], 'station_points': station_points, 'offset': offset}
    span = obj['span']
    a, b = np.array(span['endpoints_native'])
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    scale = float(np.linalg.norm(b - a))
    mid = (a + b) / 2
    offset = scale * p['rules']['door_reference']['approach_offset_to_span']
    return {'axis': u, 'normal': n, 'mid': mid, 'scale': scale, 'anchors': [(mid + sign * n * offset).tolist() for sign in (-1, 1)], 'station_points': [[(a + (b - a) * f + sign * n * offset).tolist() for f in p['rules']['side_reference']['station_fractions']] for sign in (-1, 1)]}
