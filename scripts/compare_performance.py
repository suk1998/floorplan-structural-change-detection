"""Compare private performance artifacts without hiding raw confidence differences."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.performance_check import canonical


def compare(before,after):
    a=json.loads((before/'result.json').read_text(encoding='utf8'))
    b=json.loads((after/'result.json').read_text(encoding='utf8'))
    critical={key:a[key]==b[key] for key in ('events','changes','rows','viewer_rows',
        'reference_object_relations','target_objects','correspondences')}
    critical['Korean_explanations']=[v['customer_description_ko'] for v in a['interpretations']]==[v['customer_description_ko'] for v in b['interpretations']]
    pa=json.loads((before/'performance.json').read_text(encoding='utf8'))
    pb=json.loads((after/'performance.json').read_text(encoding='utf8'))
    critical.update({key:pa['hashes'][key]==pb['hashes'][key] for key in ('added','removed','alignment','ctx','unified','csv','png')})
    differences=[]
    def walk(x,y,path=''):
        if isinstance(x,dict) and isinstance(y,dict) and x.keys()==y.keys():
            for k in x:walk(x[k],y[k],path+'/'+k)
        elif isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
            for i,(u,v) in enumerate(zip(x,y)):walk(u,v,path+'/'+str(i))
        elif x!=y:
            score=path.endswith('/target_engine_score') and isinstance(x,(int,float)) and isinstance(y,(int,float))
            differences.append(dict(path=path,confidence_only=score,absolute_difference=abs(x-y) if score else None))
    walk(canonical(a),canonical(b))
    def raw(folder):
        files=list((folder/'runtime/ocr_cache').glob('*/ppocrv6_live_observations.json'))
        if len(files)!=1:raise ValueError('Expected exactly one source-validated OCR run per benchmark folder')
        return json.loads(files[0].read_text(encoding='utf8'))['observations']
    oa,ob=raw(before),raw(after);changed_scores=[];raw_equal=len(oa)==len(ob)
    for u,v in zip(oa,ob):
        raw_equal &= {k:value for k,value in u.items() if k!='engine_score'}=={k:value for k,value in v.items() if k!='engine_score'}
        if u['engine_score']!=v['engine_score']:changed_scores.append(abs(u['engine_score']-v['engine_score']))
    return dict(critical_outputs_exact=critical,raw_OCR_non_score_fields_exact=raw_equal,
        raw_OCR_records=[len(oa),len(ob)],raw_score_changes=len(changed_scores),
        maximum_raw_score_difference=max(changed_scores,default=0),internal_JSON_exact=not differences,
        internal_differences=len(differences),internal_confidence_differences_only=all(d['confidence_only'] for d in differences),
        maximum_internal_confidence_difference=max((d['absolute_difference'] or 0 for d in differences),default=0),
        differences=differences,passed=all(critical.values()) and raw_equal and all(d['confidence_only'] for d in differences))


def main():
    p=argparse.ArgumentParser();p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    output=args.out.resolve()
    if output.is_relative_to(ROOT) or output.exists():raise ValueError('Use a new private evidence file outside the public tree')
    result=compare(args.before,args.after);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='differences'}))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
