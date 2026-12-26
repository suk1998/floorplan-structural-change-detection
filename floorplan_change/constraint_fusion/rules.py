"""Drawing independent constraints. Review annotations are never imported here."""
RULES = dict(version='constraint-cooperative/1.2', wall_face_coverage=.90,
    wall_orientation_sine=.035, wall_match_max_radii=4., material_overlap_fraction=.12,
    endpoint_support_span_fraction=.18, side_station_fractions=[.25,.5,.75],
    side_min_agreement=2, symbol_object_search_radii=6., assignment_unmatched_cost=.80,
    assignment_global_margin=.10, numeric_coverage=.85, numeric_overlap=.45,
    wall_change_tolerance_native_px=1.0, monotonic_constraints=True,
    same_source_derivatives_independent=False, room_names_used_as_rules=False,
    target_full_CTX_required=False, GT_input=False)
