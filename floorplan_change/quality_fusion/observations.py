"""Observation-domain guards and reuse of the existing circular glyph matcher."""
from functools import lru_cache
import hashlib,re

import cv2
import numpy as np
from shapely.geometry import box

from floorplan_change.circular_symbol_library import load_library,DEFAULT_LIBRARY
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.space_symbol_library import _tight,_score
from floorplan_change.cooperative.common import canonical,center
from .rules import RULES


def text_domain(text):
    value=canonical(text)
    if re.fullmatch(r'[+-]?\d[\d,.]*',value):return 'DIMENSION'
    if re.fullmatch(r'[A-Z]+/\d+',value):return 'CIRCULAR_CODE'
    return 'GENERAL_TEXT'


def domain(text,bounds,anchors):
    shape=box(*bounds);hits=[]
    for anchor in anchors:
        contained=shape.intersection(box(*anchor['bbox'])).area/max(shape.area,1e-8)
        if contained>=.80:hits.append((contained,anchor['kind'],anchor['anchor_id']))
    if hits:
        hits.sort(reverse=True)
        return {'kind':hits[0][1],'anchor_ids':[a[2] for a in hits],'basis':'ORIGINAL_SYMBOL_FRAME_CONTAINMENT'}
    return {'kind':text_domain(text),'anchor_ids':[],'basis':'OBSERVED_TEXT_LEXICAL_FORM'}


def compatible(before,after):
    return before['kind']==after['kind']


def glyph_mask(gray,geometry,half):
    b=geometry[half+'_bbox_native'];cx,cy=geometry['center_native'];radius=geometry['radius_native_px']
    yy,xx=np.indices(gray.shape);xx=xx+b[0]+.5;yy=yy+b[1]+.5
    inside=((xx-cx)**2+(yy-cy)**2)<(radius*.8)**2
    inside &= np.abs(yy-cy)>max(1.,radius*.08)
    return _tight((gray<180)&inside)


@lru_cache(maxsize=1)
def prepared_library():
    data,samples=load_library();prepared=[]
    for s in samples:
        # Public templates deliberately omit original frame pixels/coordinates.
        # Preserve readings as unresolved instead of failing the whole fusion.
        if 'frame_gray' not in s or 'source' not in s:continue
        half='upper' if s['kind']=='NUMBER' else 'lower'
        mask=glyph_mask(np.asarray(s['frame_gray']),s['source']['geometry'],half)
        if mask is not None:prepared.append((s,mask))
    return data,prepared,hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest()


def recheck_symbols(frame,anchors):
    data,samples,sha=prepared_library();audit=[]
    for anchor in anchors:
        if anchor['kind']!='CIRCULAR_CODE':continue
        g,crops=frame_crops(frame,dict(frame_id=frame.frame_id,coordinate_id=frame.native_coordinate.coordinate_id,
            bbox_native=anchor['bbox'],center_native=anchor['center']))
        components={};accepted=[]
        for half,kind in (('lower','TYPE'),('upper','NUMBER')):
            query=glyph_mask(cv2.cvtColor(crops[half],cv2.COLOR_BGR2GRAY),g,half);best={}
            if query is not None:
                for s,template in samples:
                    if s['kind']!=kind:continue
                    score=_score(query,template,kind)
                    if score is not None and (s['value'] not in best or score>best[s['value']]['score']):
                        best[s['value']]={'value':s['value'],'score':score,'source_sample_id':s['sample_id']}
            ranks=sorted(best.values(),key=lambda v:(-v['score'],v['value']))
            margin=ranks[0]['score']-ranks[1]['score'] if len(ranks)>1 else 0.
            minimum=RULES['identifier_min_score'] if kind=='NUMBER' else RULES['component_min_score']
            valid=bool(ranks and ranks[0]['score']>=minimum and margin>=RULES['component_min_margin'])
            components[kind]={'ranks':ranks,'margin':margin,'supported':valid}
            accepted.append(ranks[0]['value'] if valid else None)
        original=anchor['reading'];parts=str(original).split('/')
        values=[accepted[i] or (parts[i] if len(parts)==2 else None) for i in (0,1)]
        revised='/'.join(values) if all(values) else original
        anchor['original_map_reading']=original;anchor['reading']=revised
        anchor['glyph_reading_supported']=all(accepted)
        row={'anchor_id':anchor['anchor_id'],'original_map_reading':original,'rechecked_reading':revised,
            'components':components,'complete_components_supported':all(accepted),'library_sha256':sha,
            'existing_crop_and_score_reused':True,'TBox_used':False,'new_recognition_model':False,
            'same_source_views_are_independent_votes':False,
            'source_library_is_not_independent_test':True}
        anchor['glyph_recheck']=row;audit.append(row)
    return audit
