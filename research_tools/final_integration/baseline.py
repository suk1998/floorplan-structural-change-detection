"""Run the unchanged aligned-image detector on one real drawing pair."""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import cv2
import numpy as np

from floorplan_change import Config, run_pipeline
from floorplan_change.ui.pdf_loader import load_frame
from research_tools.full_roi_tile_structure.prepare import ROOT, read, dump, sha


def subject_roi(unified):
    reviewed = [s for s in unified['observations'] if s['review_candidate']]
    bounds = np.asarray([s['geometry']['native']['bbox'] for s in reviewed])
    h = float(np.median([s['geometry']['native']['height'] for s in reviewed if s['kind'] == 'SPACE_NAME']))
    low, high = bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)
    # Existing source-context margin: data-scaled, no floor-type coordinate rule.
    margin = max(4*h, float(max(high-low))*.05)
    frame = unified['frame']
    return [max(0., low[0]-margin), max(0., low[1]-margin),
            min(float(frame['width']), high[0]+margin), min(float(frame['height']), high[1]+margin)]


def frames_for(case):
    maps = [read(ROOT / f'comparison_validation/unified_symbol_map_v1/{case.lower()}-{suffix}/unified_symbol_map.json') for suffix in ('reference', 'target')]
    sources = {sha(path): path for path in (ROOT / 'source_drawings').glob('*.pdf')}
    frames = [load_frame(sources[m['frame']['source_sha256']], role,
                         page=m['frame']['page_index']+1, zoom=m['frame']['render_scale'])
              for m, role in zip(maps, ('REFERENCE', 'TARGET'))]
    return frames, maps, [sources[m['frame']['source_sha256']] for m in maps]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=('84A', '84B', '84C'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / 'comparison_validation/final_integration_v1'):
        raise ValueError('Use a new final-integration result directory.')
    frames, maps, sources = frames_for(args.case)
    bbox = subject_roi(maps[1])
    target = frames[1]
    cfg = Config(roi=(bbox[0]/target.width, bbox[1]/target.height, bbox[2]/target.width, bbox[3]/target.height))
    out.mkdir(parents=True)
    start = time.perf_counter()
    try:
        result = run_pipeline(*frames, config=cfg, output_dir=out)
    except Exception as exc:
        dump(out / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc),
             'config': asdict(cfg), 'roi_native': bbox, 'diagnostics': str(getattr(exc, 'diagnostics', {}))})
        raise
    np.savez_compressed(out / 'raster_masks.npz', added=result['added_mask'], removed=result['removed_mask'],
                        comparable=result['comparison_mask'])
    dump(out / 'baseline_summary.json', {'case': args.case, 'roi_native': bbox, 'config': asdict(cfg),
        'alignment': result['alignment_result'].metadata(), 'changes': len(result['changes']),
        'structural_candidates': len(result['structural_candidates']), 'review_regions': len(result['review_regions']),
        'non_structural_regions': len(result['non_structural_regions']),
        'elapsed_seconds': time.perf_counter()-start, 'geometry_events': result['changes'],
        'source_sha256': [sha(p) for p in sources], 'pipeline_code_sha256': sha(ROOT / 'floorplan_change/pipeline.py')})
    print({'case': args.case, 'alignment': result['alignment_result'].validation_status, 'changes': len(result['changes']),
           'structural': len(result['structural_candidates']), 'review': len(result['review_regions']),
           'non_structural': len(result['non_structural_regions']), 'seconds': time.perf_counter()-start}, flush=True)


if __name__ == '__main__':
    main()
