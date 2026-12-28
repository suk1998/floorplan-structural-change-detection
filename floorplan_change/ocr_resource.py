"""One serialized existing CPU OCR reader per process; no images retained."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import RLock
from .cpu_runtime import thread_limit,configure_blas
from .performance import optimized,stage

_lock=RLock()


def create_reader(det,rec,folder,threads):
    from paddleocr import PaddleOCR
    options={'cpu_threads':threads} if threads is not None else {}
    with stage('ocr_model_load',cpu_threads=threads):
        reader=PaddleOCR(text_detection_model_name=det,text_detection_model_dir=str(Path(folder)/det),
            text_recognition_model_name=rec,text_recognition_model_dir=str(Path(folder)/rec),
            use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,
            enable_mkldnn=False,device='cpu',**options)
        configure_blas()
        return reader


@lru_cache(maxsize=1)
def cached_reader(det,rec,folder,threads,weights_identity):
    return create_reader(det,rec,folder,threads)


@contextmanager
def reader_session(det,rec,folder):
    # Hold through generator consumption: Paddle's predictor is not shared concurrently.
    with stage('ocr_reader_wait'):
        _lock.acquire()
    try:
        if optimized():
            identity=tuple((str((Path(folder)/n/'inference.pdiparams').resolve()),
                (Path(folder)/n/'inference.pdiparams').stat().st_size,
                (Path(folder)/n/'inference.pdiparams').stat().st_mtime_ns) for n in (det,rec))
            before=cached_reader.cache_info().hits
            reader=cached_reader(det,rec,str(Path(folder).resolve()),thread_limit(),identity)
            with stage('ocr_reader_cache',hit=cached_reader.cache_info().hits>before):pass
        else:reader=create_reader(det,rec,folder,None)
        yield reader
    finally:_lock.release()
