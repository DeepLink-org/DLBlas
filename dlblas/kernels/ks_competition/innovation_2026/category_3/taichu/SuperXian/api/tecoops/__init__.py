import os
import glob

import torch

from ._torch_ext import reshape_and_cache, flash_attn_varlen_func

__all__ = ['reshape_and_cache', 'flash_attn_varlen_func']


def _parse_cpulist(s):
    cpus = set()
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return frozenset(cpus)


def _bind_to_device_numa():
    try:
        node = None
        for dev in glob.glob('/sys/bus/pci/devices/*'):
            try:
                with open(dev + '/class') as f:
                    if f.read().strip() == '0x120000':  # Processing accelerators
                        with open(dev + '/numa_node') as f2:
                            node = int(f2.read().strip())
                            break
            except Exception:
                continue
        if node is None:
            return
        with open('/sys/devices/system/node/node%d/cpulist' % node) as f:
            cpus = _parse_cpulist(f.read().strip())
        if not cpus:
            return
        for tid in os.listdir('/proc/self/task'):
            try:
                os.sched_setaffinity(int(tid), cpus)
            except Exception:
                pass
    except Exception:
        pass


_bind_to_device_numa()
