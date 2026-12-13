"""Bounded retries for shared status files; training stdout stays on node-local disk."""
import errno
import json
import os
from pathlib import Path
import tempfile
import time

RETRYABLE={errno.EIO,errno.ESTALE,errno.ETIMEDOUT}


def retry_io(operation,attempts=4,delay=1):
    for attempt in range(attempts):
        try:return operation()
        except OSError as error:
            if error.errno not in RETRYABLE or attempt+1==attempts:raise
            time.sleep(delay)


def atomic_bytes(target,content):
    target=Path(target)
    def write():
        fd,name=tempfile.mkstemp(prefix='.'+target.name+'-',dir=target.parent)
        try:
            with os.fdopen(fd,'wb') as stream:stream.write(content)
            os.replace(name,target)
        finally:
            try:os.unlink(name)
            except FileNotFoundError:pass
    retry_io(write)


def atomic_json(target,data):
    atomic_bytes(target,json.dumps(data,indent=2).encode())


def safe_print(*args,**kwargs):
    try:print(*args,**kwargs)
    except OSError as error:
        if error.errno not in RETRYABLE|{errno.EPIPE}:raise
        # A broken ATP console must not terminate healthy training.
        with (Path('/tmp')/f'mmaudio-console-{os.getpid()}.log').open('a') as stream:
            stream.write(' '.join(map(str,args))+'\n')


_synced={}
def sync_log(local,target):
    local,target=Path(local),Path(target)
    try:
        stat=local.stat();stamp=(stat.st_size,stat.st_mtime_ns)
        if _synced.get(str(target))==stamp:return True
        atomic_bytes(target,local.read_bytes());_synced[str(target)]=stamp
        return True
    except OSError as error:
        safe_print(json.dumps({'warning':'log_sync_deferred','source':str(local),'target':str(target),'error':repr(error)}),flush=True)
        return False
