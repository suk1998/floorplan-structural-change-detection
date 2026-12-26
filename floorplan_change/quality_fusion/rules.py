RULES=dict(version='quality-cooperative/1',component_min_score=.70,component_min_margin=.15,
    identifier_min_score=.80,native_numeric_min_coverage=.85,verified_shape_min_pixels=3,
    property_tolerance_native_px=1.,interval_overlap_min=.75,
    observation_domains=['SPACE_NAME','CIRCULAR_CODE','DIMENSION','GENERAL_TEXT'],
    cross_domain_change_claim_allowed=False,ground_truth_input=False,
    ambiguous_union_is_object_support=False,ocr_min_reading_score=.80)
