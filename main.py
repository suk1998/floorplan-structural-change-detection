"""Compare PDF pages or raster images and mark differences on original Target."""
import argparse
import json
from pathlib import Path
from floorplan_change import Config, run_pipeline
from floorplan_change.evaluation import load_ground_truth
from floorplan_change.ui.pdf_loader import load_frame
from floorplan_change.roi_ocr import OCRBackendUnavailable, run_roi_ocr
from floorplan_change.roi import roi_file_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare aligned images and highlight only changed Target pixels")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--ref-page", type=int, default=1)
    parser.add_argument("--target-page", type=int, default=1)
    parser.add_argument("--zoom", type=float, default=2.)
    parser.add_argument("--ref-zoom", type=float, help="Override --zoom for the Reference PDF")
    parser.add_argument("--target-zoom", type=float, help="Override --zoom for the Target PDF")
    parser.add_argument("--output", default="comparison_output")
    region = parser.add_mutually_exclusive_group(required=True)
    region.add_argument("--roi", help="Subject rectangle in Target coordinates: normalized x1,y1,x2,y2")
    region.add_argument("--roi-polygon", help="JSON file containing a normalized Target polygon or rectangle")
    parser.add_argument("--skip-registration", action="store_true")
    parser.add_argument("--pixel-tolerance", type=int, default=1)
    parser.add_argument("--color-tolerance", type=int, default=35)
    parser.add_argument("--ink-threshold", type=int, default=210)
    parser.add_argument("--min-change-area", type=int, default=12)
    parser.add_argument("--grouping-radius", type=int, default=3)
    parser.add_argument("--ground-truth", help="JSON: Target pixel boxes [x,y,width,height]")
    parser.add_argument("--roi-ocr-only", action="store_true")
    parser.add_argument("--ocr-lang", default="kor+eng")
    parser.add_argument("--ocr-psm", type=int, default=11)
    args = parser.parse_args(argv)
    try:
        roi_settings = (roi_file_settings(json.loads(Path(args.roi_polygon).read_text(encoding="utf-8")))
                        if args.roi_polygon else {"roi": tuple(map(float, args.roi.split(",")))})
        cfg = Config(
            registration=not args.skip_registration, pixel_tolerance=args.pixel_tolerance,
            color_tolerance=args.color_tolerance, ink_threshold=args.ink_threshold,
            min_change_area=args.min_change_area, grouping_radius=args.grouping_radius, **roi_settings)
        truth = load_ground_truth(args.ground_truth) if args.ground_truth else None
        ref_frame = load_frame(args.ref, "REFERENCE", args.ref_page,
                               args.ref_zoom if args.ref_zoom is not None else args.zoom)
        target_frame = load_frame(args.target, "TARGET", args.target_page,
                                  args.target_zoom if args.target_zoom is not None else args.zoom)
        if args.roi_ocr_only:
            result = run_roi_ocr(ref_frame.image, target_frame.image, cfg, args.ocr_lang, args.ocr_psm, args.output)
        else:
            result = run_pipeline(ref_frame, target_frame, args.output, cfg, ground_truth=truth)
    except (ValueError, OSError, OCRBackendUnavailable) as exc:
        parser.exit(2, f"Comparison failed: {exc}\n")
    if args.roi_ocr_only:
        print(f"ROI OCR: ref_room_labels={len(result['ref']['room_labels'])}, "
              f"target_room_labels={len(result['target']['room_labels'])}, "
              f"ref_window_symbols={len(result['ref']['window_symbols'])}, "
              f"target_window_symbols={len(result['target']['window_symbols'])}; "
              f"output: {Path(args.output).resolve()}")
        return result
    print(f"Changed regions: {len(result['changes'])}; output: {Path(args.output).resolve()}")
    print(f"Compared area: {result['alignment']['comparison_coverage']:.1%} of requested Target area")
    for region in result["changes"]:
        print(f"{region['change_id']} {','.join(region['change_types'])} "
              f"bbox={region['bbox']} added={region['added_pixels']} removed={region['removed_pixels']}")
    return result


if __name__ == "__main__":
    main()
