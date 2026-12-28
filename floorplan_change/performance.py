"""Process-level stage measurements and request-local reuse, without drawing content."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path
import threading
import time

import psutil

_active=ContextVar('fscd_performance',default=None)
_stack=ContextVar('fscd_performance_stack',default=())
_resources=ContextVar('fscd_execution_resources',default=None)


def optimized():return os.environ.get('FSCD_OPTIMIZATIONS','1')!='0'


def current_profile():return _active.get()


def cgroup_cpu():
    try:
        fields=dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
        return {k:int(fields[k]) for k in ('usage_usec','nr_throttled','throttled_usec') if k in fields}
    except (OSError,ValueError):return None


def container_limits():
    values={}
    for name in ('cpu.max','memory.max','memory.current'):
        try:values[name]=Path('/sys/fs/cgroup',name).read_text().strip()
        except OSError:values[name]=None
    return values


class Profile:
    def __init__(self,action,interval=.05):
        self.action=action;self.rows=[];self.interval=interval;self.process=psutil.Process()
        self.live={};self.lock=threading.RLock();self.stop=threading.Event()

    def rss(self):return self.process.memory_info().rss

    def sample(self):
        while not self.stop.wait(self.interval):
            rss=self.rss()
            with self.lock:
                for row in self.live.values():row['rss_peak_bytes']=max(row['rss_peak_bytes'],rss)

    def __enter__(self):
        self.started=time.perf_counter();self.cpu=time.process_time();self.rss_start=self.rss();self.cg=cgroup_cpu()
        self.token=_active.set(self);self.stack_token=_stack.set(())
        self.worker=threading.Thread(target=self.sample,daemon=True);self.worker.start()
        self.root=stage('action_total');self.root.__enter__();return self

    def __exit__(self,*exc):
        self.root.__exit__(*exc);self.stop.set();self.worker.join(timeout=1);_active.reset(self.token);_stack.reset(self.stack_token)
        self.wall=time.perf_counter()-self.started;self.cpu_seconds=time.process_time()-self.cpu
        self.rss_end=self.rss();self.cg_end=cgroup_cpu()

    def report(self):
        from .cpu_runtime import pool_diagnostics
        for row in self.rows:
            children=[r for r in self.rows if r['parent_id']==row['id']]
            for field in ('wall_seconds','cpu_seconds'):
                row['exclusive_'+field]=max(0.,row[field]-sum(r[field] for r in children))
        return dict(version='fscd-performance/1',action=self.action,optimized=optimized(),
            wall_seconds=self.wall,cpu_seconds=self.cpu_seconds,
            cpu_percent_one_core=100*self.cpu_seconds/max(self.wall,1e-9),rss_start_bytes=self.rss_start,
            rss_end_bytes=self.rss_end,rss_peak_bytes=max((r['rss_peak_bytes'] for r in self.rows),default=self.rss_end),
            sampling_interval_seconds=self.interval,stages=self.rows,
            stage_calls=dict(Counter(r['stage'] for r in self.rows)),cgroup_cpu_start=self.cg,cgroup_cpu_end=self.cg_end,
            cpu_threads=os.environ.get('FSCD_CPU_THREADS'),
            container_limits=container_limits(),
            numerical_pools=pool_diagnostics(),
            measurement_scope='Process CPU/RSS; inclusive nested stages; other sessions and sampling overhead included. Peaks are sampled, not allocation totals.')


@contextmanager
def stage(name,**details):
    profile=_active.get()
    if profile is None:
        yield None;return
    parents=_stack.get();row=dict(id=len(profile.rows),parent_id=parents[-1] if parents else None,
        stage=name,details=details,rss_start_bytes=profile.rss(),rss_peak_bytes=profile.rss())
    with profile.lock:profile.rows.append(row);profile.live[row['id']]=row
    token=_stack.set((*parents,row['id']));start=time.perf_counter();cpu=time.process_time();cg=cgroup_cpu()
    try:yield row
    except BaseException:
        row['failed']=True;raise
    finally:
        wall=time.perf_counter()-start;used=time.process_time()-cpu;end=cgroup_cpu()
        row.update(wall_seconds=wall,cpu_seconds=used,cpu_percent_one_core=100*used/max(wall,1e-9),rss_end_bytes=profile.rss())
        row['rss_peak_bytes']=max(row['rss_peak_bytes'],row['rss_end_bytes'])
        row['rss_delta_bytes']=row['rss_end_bytes']-row['rss_start_bytes']
        row['cgroup_cpu_delta']={k:end[k]-cg[k] for k in cg.keys()&end.keys()} if cg is not None and end is not None else None
        with profile.lock:profile.live.pop(row['id'],None)
        _stack.reset(token)


def measured(name):
    def decorate(function):
        @wraps(function)
        def call(*args,**kwargs):
            frame=getattr(args[0],'frame',args[0]) if args else None
            with stage(name,role=getattr(frame,'role',None)):
                return function(*args,**kwargs)
        return call
    return decorate


@contextmanager
def resources():
    if _resources.get() is not None:
        yield;return
    token=_resources.set({})
    try:yield
    finally:_resources.reset(token)


def request_cache():return _resources.get() if optimized() else None
