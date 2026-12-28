"""Frozen, drawing-independent association criteria (not detector models)."""
import hashlib
import json
import re
import unicodedata

import cv2
import numpy as np
from shapely.geometry import box

from comparison_validation.stage06_text_change.text_change import local_visual_masks


RULES = {'version':'cooperative-change/1', 'anchor_search_radii':4., 'anchor_radius_ratio_max':1.5,
    'anchor_accept_cost':.65, 'anchor_uniqueness_margin':.15,
    'weights':{'position':.45,'surrounding_geometry':.30,'composition':.15,'space_context':.10},
    'native_ocr_min_overlap_fraction':.45,'native_ocr_near_best_ratio':.90,
    'native_word_min_target_coverage':.85,'glyph_same_similarity':.96,
    'changed_shape_min_pixels':3, 'object_geometry_min_pixels':12,
    'movement_min_pixels':2.,'movement_search_radii':8.,'movement_shape_iou':.90,
    'movement_uniqueness_margin':.15,'raw_geometry_owner_min_fraction':.60,
    'symbol_content_used_for_identity':False,'same_source_derivatives_are_independent_votes':False,
    'target_CTX_required':False,'TBox_used':False,'GT_input':False}


def uid(prefix, data):
    return prefix+':'+hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:24]


def transform(points, matrix):
    p=np.c_[np.asarray(points,float),np.ones(len(points))]@np.asarray(matrix).T
    return p[:,:2]/p[:,2,None]


def project_bbox(bounds,matrix):
    x,y,a,b=bounds
    p=transform([[x,y],[a,y],[a,b],[x,b]],matrix)
    return [*p.min(axis=0),*p.max(axis=0)]


def center(bounds):
    return (np.asarray(bounds[:2])+bounds[2:])/2


def union_bounds(bounds):
    a=np.asarray(bounds,float)
    return [*a[:,:2].min(axis=0),*a[:,2:].max(axis=0)]


def overlap(a,b):
    left,right=box(*a),box(*b)
    return left.intersection(right).area/max(1e-8,min(left.area,right.area))


def canonical(text):
    # Existing numeric normalization is deliberately not allowed to turn an
    # ambiguous decimal separator into a thousands separator.
    value=re.sub(r'\s+','',unicodedata.normalize('NFKC',str(text or '')))
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+',value):value=value.replace(',','')
    return value


class VisualEvidence:
    def __init__(self,geometry):
        self.geometry=geometry
        self.reference=geometry['alignment_result'].aligned_reference
        self.target=geometry['alignment_result'].target_image
        self.valid=geometry['comparison_mask']>0
        self.channels=local_visual_masks(self.reference,self.target,self.valid)
        self.ink_reference=cv2.cvtColor(self.reference,cv2.COLOR_BGR2GRAY)<210
        self.ink_target=cv2.cvtColor(self.target,cv2.COLOR_BGR2GRAY)<210
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        self.near_reference=cv2.dilate(self.ink_reference.astype(np.uint8),kernel)>0
        self.near_target=cv2.dilate(self.ink_target.astype(np.uint8),kernel)>0

    def mask(self,bounds):
        x,y,a,b=bounds;h,w=self.valid.shape
        x,y=max(0,int(np.floor(x))),max(0,int(np.floor(y)))
        a,b=min(w,int(np.ceil(a))),min(h,int(np.ceil(b)))
        mask=np.zeros_like(self.valid)
        if x<a and y<b:mask[y:b,x:a]=True
        return mask & self.valid

    def inspect(self,bounds,exclude=None):
        area,mask=self.local_mask(bounds,exclude)
        counts={k:{'added':int((a[area]&mask).sum()),'removed':int((r[area]&mask).sum())} for k,(a,r) in self.channels.items()}
        # T2_A and T2_C are complementary descriptions of the same pixels,
        # never independent votes. Both retain the original 1px local tolerance.
        support=max(sum(counts[k].values()) for k in ('T2_A','T2_C'))
        return {'native_comparison_bbox':list(bounds),'channels':counts,'tolerant_changed_pixels':support,
                'raw_binary_pixels':sum(counts['T2_B'].values()),'comparable_pixels':int(mask.sum()),
                'geometry_supports_change':support>=RULES['changed_shape_min_pixels'],
                'same_pixel_parent':True,'local_warp_fitted':False}

    def surrounding_similarity(self,bounds,exclude=None):
        area,mask=self.local_mask(bounds,exclude)
        rg,tg=self.ink_reference[area],self.ink_target[area]
        r,t=rg&mask,tg&mask
        nr,nt=self.near_reference[area],self.near_target[area]
        denominator=int(r.sum()+t.sum())
        if not denominator:return None
        return float(((r&nt).sum()+(t&nr).sum())/denominator)

    def local_mask(self,bounds,exclude):
        # Exactly the same integer pixel domain as mask(); avoid full-page temporaries.
        x,y,a,b=bounds;h,w=self.valid.shape
        x,y=max(0,int(np.floor(x))),max(0,int(np.floor(y)))
        a,b=min(w,int(np.ceil(a))),min(h,int(np.ceil(b)))
        area=np.s_[y:b,x:a] if x<a and y<b else np.s_[0:0,0:0]
        mask=self.valid[area]
        if exclude is not None:mask=mask & ~exclude[area]
        return area,mask
