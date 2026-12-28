"""Configure bounded CPU pools before numerical libraries are imported."""
import os
from pathlib import Path
from threading import RLock

_pool_lock=RLock()
_blas_limiter=None


def thread_limit():
    requested=max(1,min(2,int(os.environ.get('FSCD_CPU_THREADS','2'))))
    try:
        quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota!='max':requested=min(requested,max(1,int(quota)//int(period)))
    except (OSError,ValueError):pass
    return requested


def configure_environment():
    if os.environ.get('FSCD_OPTIMIZATIONS','1')=='0':return
    count=str(thread_limit());os.environ['FSCD_CPU_THREADS']=count
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]=count


def configure_opencv():
    if os.environ.get('FSCD_OPTIMIZATIONS','1')!='0':
        import cv2
        cv2.setNumThreads(thread_limit())
        configure_blas()


def configure_blas():
    """Also cover libraries loaded by Streamlit before the app entrypoint."""
    global _blas_limiter
    if os.environ.get('FSCD_OPTIMIZATIONS','1')!='0':
        from threadpoolctl import threadpool_limits
        with _pool_lock:_blas_limiter=threadpool_limits(limits=thread_limit(),user_api='blas')


def pool_diagnostics():
    from threadpoolctl import threadpool_info
    return [{k:row.get(k) for k in ('prefix','user_api','internal_api','num_threads')} for row in threadpool_info()]
