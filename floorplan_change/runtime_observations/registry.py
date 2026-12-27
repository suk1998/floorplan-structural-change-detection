"""Analysis-local inputs; no shared mutable observation cache between sessions."""
from contextlib import contextmanager
from contextvars import ContextVar

_current=ContextVar('fscd_uploaded_observations',default=None)

def current():return _current.get()

def packet(frame):return (current() or {}).get(frame.frame_id)

@contextmanager
def scope(packets):
    token=_current.set({p['frame_id']:p for p in packets})
    try:yield
    finally:_current.reset(token)
