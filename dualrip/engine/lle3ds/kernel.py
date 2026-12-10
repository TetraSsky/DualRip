"""Cooperative kernel, synchronization objects and services of one ARM11 process."""

import struct

from ..lle.cpu import CpuError
from .machine import Machine
from .dsp import HleDsp, STRUCTURES

BASE = 0x100000
STACK_TOP = 0x10000000
THREAD_STACKS = 0x30000000
HEAP = 0x08000000
HEAP_SIZE = 0x7000000
LINEAR = 0x14000000
LINEAR_SIZE = 0x4000000
FCRAM_PA = 0x20000000 # physical address of the application's linear memory
DSP_RAM = 0x1FF00000 # program half, then data half at +0x40000
TLS = 0x1FF82000
CONFIG = 0x1FF80000
RETURN_TRAP = 0x0F000000
SLEEP_STUB = RETURN_TRAP + 0x10
TICKS_PER_SECOND = 268111856
QUANTUM = 20000 # ARM11 instructions per scheduling slice
DSP_SLICE = 20000 # DSP cycles per step
CYCLES_PER_SAMPLE = 4096 # DSP cycles per output sample at 32728 Hz
TIMEOUT = 0x09401BFE
# application memory per ExHeader system mode, Old 3DS then New 3DS
OLD_MODES = {0: 0x4000000, 2: 0x6000000, 3: 0x5000000, 4: 0x4800000, 5: 0x2000000}
NEW_MODES = {1: 0x7C00000, 2: 0xB200000, 3: 0x7C00000}

SVC_NAMES = {0x01: 'ControlMemory', 0x02: 'QueryMemory', 0x08: 'CreateThread', 0x09: 'ExitThread', 0x0A: 'SleepThread',
    0x0B: 'GetThreadPriority', 0x0C: 'SetThreadPriority', 0x13: 'CreateMutex', 0x14: 'ReleaseMutex',
    0x15: 'CreateSemaphore', 0x16: 'ReleaseSemaphore', 0x17: 'CreateEvent', 0x18: 'SignalEvent', 0x19: 'ClearEvent',
    0x1A: 'CreateTimer', 0x1B: 'SetTimer', 0x1C: 'CancelTimer', 0x1D: 'ClearTimer', 0x21: 'CreateAddressArbiter',
    0x22: 'ArbitrateAddress', 0x23: 'CloseHandle', 0x24: 'WaitSynchronization1', 0x25: 'WaitSynchronizationN',
    0x27: 'DuplicateHandle', 0x28: 'GetSystemTick', 0x2D: 'ConnectToPort', 0x32: 'SendSyncRequest', 0x35: 'GetProcessId',
    0x37: 'GetThreadId', 0x38: 'GetResourceLimit', 0x39: 'GetResourceLimitLimitValues',
    0x3A: 'GetResourceLimitCurrentValues', 0x3C: 'Break', 0x3D: 'OutputDebugString'}
DSP_COMMANDS = {0x01: 'RecvData', 0x02: 'RecvDataIsReady', 0x03: 'SendData', 0x04: 'SendDataIsEmpty', 0x07: 'SetSemaphore',
    0x0C: 'ConvertProcessAddressFromDspDram', 0x0D: 'WriteProcessPipe', 0x0F: 'GetPipeReadableSize',
    0x10: 'ReadPipeIfPossible', 0x11: 'LoadComponent', 0x12: 'UnloadComponent', 0x13: 'FlushDataCache',
    0x14: 'InvalidateDataCache', 0x15: 'RegisterInterruptEvents', 0x16: 'GetSemaphoreEventHandle',
    0x17: 'SetSemaphoreMask', 0x1F: 'GetHeadphoneStatus'}

def app_memory(exheader):
    """Application memory size for the system mode of the ExHeader."""
    new, old = exheader[0x1CD] & 15, exheader[0x1CE] >> 4
    return NEW_MODES[new] if new else OLD_MODES.get(old, OLD_MODES[0])

class Thread:
    """A guest thread."""

    def __init__(self, tid, tls, priority):
        self.tid = tid
        self.tls = tls
        self.priority = priority
        self.ctx = None
        self.state = 'ready' # ready, wait, done
        self.wait = None # (kind, data)
        self.wake_tick = None
        self.result = None
        self.handle = None

class Console:
    """A process image with kernel state and the DSP driven by the dsp::DSP service."""

    def __init__(self, image, log=None):
        self.log = log or (lambda m: None)
        ta, ts, ra, rs, da, ds, bss = image.layout
        ex = image.exheader
        self.footprint = ((da + ds + bss + 0xFFF) & ~0xFFF) - BASE + struct.unpack_from('<I', ex, 0x1C)[0]
        self.app_memory = app_memory(ex)
        self.m = m = Machine()
        size = (da + ds + bss - BASE + 0xFFF) & ~0xFFF
        m.map(BASE, size)
        m.write(BASE, image.code[:min(len(image.code), size)])
        m.map(STACK_TOP - 0x100000, 0x100000)
        m.map(THREAD_STACKS, 0x1000000)
        m.map(HEAP, HEAP_SIZE)
        # linear memory is a host buffer, addressed by physical address from the DSP
        self.linear_mem = bytearray(LINEAR_SIZE)
        m.mem.map_buffer(LINEAR, LINEAR_SIZE, memoryview(self.linear_mem))
        m.map(CONFIG, 0x3000)
        m.write(CONFIG + 0x40, struct.pack('<I', self.app_memory)) # APPMEMALLOC
        m.map(TLS + 0x1000, 0x1000 * 15)
        m.map(RETURN_TRAP, 0x1000)
        m.write(RETURN_TRAP, struct.pack('<I', 0xEF0000FF)) # svc 0xFF returns to the host
        m.write(SLEEP_STUB, struct.pack('<2I', 0xEF00000A, 0xEF0000FF)) # SleepThread, then svc 0xFF
        m.cpu.vfp.fpexc = 0x40000000
        m.on_svc = self._svc
        self.heap_next = HEAP
        self.linear_next = LINEAR
        self.handles = {}
        self.next_handle = 0x100
        self.tick = 0
        self.threads = []
        self.current = None
        self.host_done = False
        self.host_tid = None
        self.config_reads = []
        # DSP RAM, 512 KiB
        self.dsp_ram = bytearray(0x80000)
        m.mem.map_buffer(DSP_RAM, 0x80000, memoryview(self.dsp_ram))
        self.dsp = HleDsp(memoryview(self.dsp_ram), self._physical)
        self.structures = None
        self.interrupts = {}
        self.semaphore_event = None
        self.loaded = False
        self.pipes = {} # pipe -> bytes waiting for the application
        self.sample_debt = 0
        self.dsp_debt = 0
        self.on_frame = None # called after each DSP frame

    def _physical(self, address, size):
        off = address - FCRAM_PA
        if 0 <= off and off + size <= LINEAR_SIZE:
            return self.linear_mem[off:off + size]
        return bytes(size)

    # handles and objects

    def handle(self, kind, obj=None):
        h = self.next_handle
        self.next_handle += 1
        self.handles[h] = [kind, obj]
        return h

    def obj(self, h):
        if h == 0xFFFF8000: # current-thread pseudo handle
            return ['thread', self.current]
        return self.handles.get(h, [None, None])

    def set(self, *values):
        for i, v in enumerate(values):
            self.m.r[i] = v & 0xFFFFFFFF

    def word(self, a):
        return self.m.word(a)

    # threads

    def new_thread(self, entry, arg, stack_top, priority, lr=RETURN_TRAP):
        tid = len(self.threads)
        t = Thread(tid, TLS + 0x200 * tid, priority)
        m = self.m
        saved = m.save() if self.current is not None else None
        m.set_cpsr(0x10)
        m.r[0], m.r[13], m.r[14] = arg & 0xFFFFFFFF, stack_top, lr
        # an odd entry address selects Thumb state
        m.set_pc(entry)
        t.ctx = m.save()
        if saved is not None:
            m.restore(saved)
        self.threads.append(t)
        t.handle = self.handle('thread', t)
        return t

    def block(self, kind, data, timeout_ns=-1):
        t = self.current
        t.state = 'wait'
        t.wait = (kind, data)
        t.wake_tick = None if timeout_ns < 0 else self.tick + timeout_ns * TICKS_PER_SECOND // 1_000_000_000
        self.m.stop()

    def wake(self, t, *regs):
        t.state = 'ready'
        t.wait = None
        t.wake_tick = None
        t.result = regs

    def signaled(self, h, t):
        """Whether a wait on h completes for thread t, consuming the object."""
        kind, o = self.obj(h)
        if kind in ('event', 'timer'):
            if o['signaled']:
                if o['reset'] == 0:
                    o['signaled'] = False
                return True
            return False
        if kind == 'mutex':
            if o['owner'] in (None, t):
                o['owner'] = t
                o['count'] += 1
                return True
            return False
        if kind == 'semaphore':
            if o['count'] > 0:
                o['count'] -= 1
                return True
            return False
        if kind == 'thread':
            return o.state == 'done'
        return True

    def peek(self, h):
        kind, o = self.obj(h)
        if kind in ('event', 'timer'):
            return o['signaled']
        if kind == 'mutex':
            return o['owner'] is None
        if kind == 'semaphore':
            return o['count'] > 0
        if kind == 'thread':
            return o.state == 'done'
        return True

    def recheck(self):
        """Wake every waiting thread whose condition holds or whose timeout passed."""
        for t in self.threads:
            if t.state != 'wait':
                continue
            kind, data = t.wait
            if kind == 'sync':
                handles, wait_all = data
                if wait_all:
                    if all(self.peek(h) for h in handles):
                        for h in handles:
                            self.signaled(h, t)
                        self.wake(t, 0, 0)
                        continue
                else:
                    for i, h in enumerate(handles):
                        if self.signaled(h, t):
                            self.wake(t, 0, i)
                            break
                    if t.state == 'ready':
                        continue
            if t.wake_tick is not None and self.tick >= t.wake_tick:
                self.wake(t, TIMEOUT if kind == 'sync' else 0, 0)

    def run_until_host_returns(self, budget, idle_limit=100000):
        m = self.m
        idles = spent = 0
        while not self.host_done:
            self.recheck()
            ready = [t for t in self.threads if t.state == 'ready']
            if not ready:
                # no ready thread, only the DSP advances
                self.pump()
                idles += 1
                if idles > idle_limit:
                    self.log('every thread waits: deadlock')
                    return False
                continue
            idles = 0
            t = min(ready, key=lambda x: (x.priority, x.tid))
            self.current = t
            m.restore(t.ctx)
            m.cpu.tls = t.tls
            if t.result:
                for i, v in enumerate(t.result):
                    m.r[i] = v & 0xFFFFFFFF
                t.result = None
            pc = m.pc | (1 if m.thumb() else 0)
            try:
                m.run(pc, RETURN_TRAP + 8, count=QUANTUM)
            except CpuError as e:
                self.log(f'thread {t.tid} stopped: {e} at pc {m.pc:#x}')
                t.state = 'done'
                if t.tid == self.host_tid:
                    return False
                continue
            t.ctx = m.save()
            # the DSP runs at half the ARM11 clock
            self.dsp_debt += QUANTUM // 2
            while self.dsp_debt >= DSP_SLICE:
                self.dsp_debt -= DSP_SLICE
                self.pump()
            spent += QUANTUM
            if spent > budget:
                self.log(f'budget spent in thread {t.tid} at pc {m.pc:#x}')
                return False
        return True

    def call(self, addr, args=(), limit=200_000_000):
        """Run a function on a new thread and return r0, or None on failure."""
        t = self.new_thread(addr, args[0] if args else 0, STACK_TOP - 0x100, 0x30)
        m = self.m
        saved = m.save()
        m.restore(t.ctx)
        for i, a in enumerate(args[:4]):
            m.r[i] = a & 0xFFFFFFFF
        # arguments past the fourth go on the stack
        for i, a in enumerate(args[4:]):
            m.write(STACK_TOP - 0x100 + 4 * i, struct.pack('<I', a & 0xFFFFFFFF))
        t.ctx = m.save()
        m.restore(saved)
        self.host_tid = t.tid
        self.host_done = False
        ok = self.run_until_host_returns(limit)
        result = m.r[0]
        t.state = 'done'
        return result if ok else None

    def wait(self, seconds):
        """Run the guest threads for the given number of seconds."""
        ns = int(seconds * 1_000_000_000)
        return self.call(SLEEP_STUB, (ns & 0xFFFFFFFF, ns >> 32), limit=10_000_000_000)

    # the DSP

    def pump(self):
        """Advance the DSP by one slice, emitting samples and computing frames."""
        self.tick += DSP_SLICE * 2
        if not self.loaded:
            return
        self.sample_debt += DSP_SLICE
        dsp = self.dsp
        while self.sample_debt >= CYCLES_PER_SAMPLE:
            self.sample_debt -= CYCLES_PER_SAMPLE
            if not dsp.pending and dsp.on:
                dsp.frame()
                self.signal_interrupt(2, 2)
                if self.on_frame is not None:
                    self.on_frame()
            if dsp.pending:
                dsp.play(1)
            else:
                dsp.pcm.extend((0, 0))

    def signal_interrupt(self, kind, channel):
        h = self.interrupts.get((kind, channel))
        if h is not None:
            self.obj(h)[1]['signaled'] = True

    # kernel calls

    def _svc(self):
        m = self.m
        pc = m.pc
        num = m.word(pc - 4) & 0xFF
        r = m.r
        if num == 0xFF:
            if self.current is not None and self.current.tid == self.host_tid:
                self.host_done = True
            else:
                self.current.state = 'done'
            m.stop()
            return
        name = SVC_NAMES.get(num, f'svc_{num:#x}')
        handler = getattr(self, 'svc_' + name, None)
        if handler is None:
            self.log(f'{name} unhandled at {pc - 4:#x}')
            self.set(0)
            return
        handler(list(r[:6]))

    def svc_ControlMemory(self, r):
        op, addr0, size = r[0], r[1], r[3]
        if op & 0x10000:
            out = self.linear_next
            self.linear_next += (size + 0xFFF) & ~0xFFF
        else:
            out = addr0 or self.heap_next
            self.heap_next = max(self.heap_next, out + ((size + 0xFFF) & ~0xFFF))
        self.set(0, out)

    def svc_QueryMemory(self, r):
        self.set(0, r[2] & ~0xFFF, 0x1000, 3, 5, 0)

    def svc_CreateThread(self, r):
        priority, entry, arg, stack_top = r[0], r[1], r[2], r[3]
        t = self.new_thread(entry, arg, stack_top, priority)
        self.set(0, t.handle)

    def svc_ExitThread(self, r):
        self.current.state = 'done'
        self.m.stop()

    def svc_SleepThread(self, r):
        ns = r[0] | (r[1] << 32)
        if ns >= 1 << 63:
            ns = 0
        self.set(0)
        self.block('sleep', None, max(ns, 1))

    def svc_GetThreadPriority(self, r):
        self.set(0, self.current.priority)

    def svc_SetThreadPriority(self, r):
        self.set(0)

    def svc_CreateMutex(self, r):
        self.set(0, self.handle('mutex', {'owner': self.current if r[1] else None, 'count': 1 if r[1] else 0}))

    def svc_ReleaseMutex(self, r):
        kind, o = self.obj(r[0])
        if kind == 'mutex' and o['owner'] is self.current:
            o['count'] -= 1
            if o['count'] <= 0:
                o['owner'] = None
                o['count'] = 0
        self.set(0)

    def svc_CreateSemaphore(self, r):
        self.set(0, self.handle('semaphore', {'count': r[1], 'max': r[2]}))

    def svc_ReleaseSemaphore(self, r):
        kind, o = self.obj(r[1])
        before = o['count']
        o['count'] = min(o['max'], o['count'] + r[2])
        self.set(0, before)

    def svc_CreateEvent(self, r):
        self.set(0, self.handle('event', {'signaled': False, 'reset': r[1]}))

    def svc_SignalEvent(self, r):
        if self.semaphore_event is not None and r[0] == self.semaphore_event:
            self.set(0) # the DSP semaphore, the emulated DSP needs no signal
            return
        kind, o = self.obj(r[0])
        if kind == 'event':
            o['signaled'] = True
        self.set(0)

    def svc_ClearEvent(self, r):
        kind, o = self.obj(r[0])
        if kind == 'event':
            o['signaled'] = False
        self.set(0)

    def svc_CreateTimer(self, r):
        self.set(0, self.handle('timer', {'signaled': False, 'reset': r[1]}))

    def svc_SetTimer(self, r):
        self.set(0)

    def svc_CancelTimer(self, r):
        self.set(0)

    svc_ClearTimer = svc_ClearEvent

    def svc_CreateAddressArbiter(self, r):
        self.set(0, self.handle('arbiter'))

    def svc_ArbitrateAddress(self, r):
        addr, kind, value = r[1], r[2], r[3] if r[3] < 0x80000000 else r[3] - (1 << 32)
        mem = struct.unpack('<i', self.m.read(addr, 4))[0]
        if kind == 0: # signal
            waiting = [t for t in self.threads if t.state == 'wait' and t.wait == ('arbiter', addr)]
            waiting.sort(key=lambda t: (t.priority, t.tid))
            for t in waiting[:len(waiting) if value < 0 else value]:
                self.wake(t, 0)
            self.set(0)
            return
        if kind in (1, 3): # wait if less than
            self.set(0)
            if mem < value:
                self.block('arbiter', addr, r[4] | (r[5] << 32) if kind == 3 else -1)
            return
        if kind in (2, 4): # decrement and wait if less than
            self.set(0)
            if mem < value:
                self.m.write(addr, struct.pack('<i', mem - 1))
                self.block('arbiter', addr, r[4] | (r[5] << 32) if kind == 4 else -1)
            return
        self.set(0)

    def svc_CloseHandle(self, r):
        self.set(0)

    def svc_WaitSynchronization1(self, r):
        h = r[0]
        timeout = r[2] | (r[3] << 32)
        timeout = -1 if timeout >= 1 << 63 else timeout
        if self.signaled(h, self.current):
            self.set(0)
            return
        if timeout == 0:
            self.set(TIMEOUT)
            return
        self.set(0)
        self.block('sync', ([h], False), timeout)

    def svc_WaitSynchronizationN(self, r):
        timeout = r[0] | (r[4] << 32)
        timeout = -1 if timeout >= 1 << 63 else timeout
        handles = list(struct.unpack(f'<{r[2]}I', self.m.read(r[1], 4 * r[2])))
        wait_all = r[3] != 0
        t = self.current
        if wait_all:
            if all(self.peek(h) for h in handles):
                for h in handles:
                    self.signaled(h, t)
                self.set(0, 0)
                return
        else:
            for i, h in enumerate(handles):
                if self.signaled(h, t):
                    self.set(0, i)
                    return
        if timeout == 0:
            self.set(TIMEOUT, 0)
            return
        self.set(0, 0)
        self.block('sync', (handles, wait_all), timeout)

    def svc_DuplicateHandle(self, r):
        self.set(0, r[1])

    def svc_GetSystemTick(self, r):
        self.tick += 64
        self.set(self.tick & 0xFFFFFFFF, self.tick >> 32)

    def svc_GetProcessId(self, r):
        self.set(0, 0x28)

    def svc_GetThreadId(self, r):
        self.set(0, self.current.tid)

    def svc_GetResourceLimit(self, r):
        self.set(0, self.handle('limit'))

    def _resource_values(self, r, current):
        values, names, count = r[0], r[2], r[3]
        for k in range(count):
            name = self.m.word(names + 4 * k)
            # resource 1 is committed memory, the others are object counts
            if name == 1:
                v = (self.footprint + self.heap_next - HEAP) if current else self.app_memory
            else:
                v = 0 if current else 64
            self.m.write(values + 8 * k, struct.pack('<q', v))
        self.set(0)

    def svc_GetResourceLimitLimitValues(self, r):
        self._resource_values(r, False)

    def svc_GetResourceLimitCurrentValues(self, r):
        self._resource_values(r, True)

    def svc_Break(self, r):
        self.log(f'Break({r[0]:#x}) at {self.m.pc:#x}')
        self.current.state = 'done'
        self.m.stop()

    def svc_OutputDebugString(self, r):
        self.set(0)

    def svc_ConnectToPort(self, r):
        name = self.m.read(r[1], 12).split(b'\0')[0].decode(errors='replace')
        self.set(0, self.handle('service', name))

    # services

    def svc_SendSyncRequest(self, r):
        kind, service = self.obj(r[0])
        cmd = self.current.tls + 0x80
        header = self.m.word(cmd)
        words = struct.unpack('<16I', self.m.read(cmd + 4, 64))
        reply = {'srv:': self.ipc_srv, 'cfg:u': self.ipc_cfg, 'dsp::DSP': self.ipc_dsp}.get(service)
        out = reply(header, words) if reply else None
        if out is None:
            out = [0]
        self.m.write(cmd, struct.pack('<I', (header & 0xFFFF0000) | (len(out) << 6)) + b''.join(struct.pack('<I', w & 0xFFFFFFFF) for w in out))
        self.set(0)

    def ipc_srv(self, header, w):
        cmd = header >> 16
        if cmd in (1, 2): # RegisterClient, EnableNotification
            return [0, 0, 0] if cmd == 2 else [0]
        if cmd == 5: # GetServiceHandle
            name = struct.pack('<2I', w[0], w[1])[:w[2]].decode(errors='replace')
            return [0, 0, self.handle('service', name)]
        return None

    def ipc_cfg(self, header, w):
        if header >> 16 == 1: # GetConfigInfoBlk2(size, block, buffer)
            size, block, addr = w[0], w[1], w[3]
            self.config_reads.append(block)
            # sound output mode: stereo
            value = {0x00070001: b'\x01'}.get(block, b'\0' * size)
            self.m.write(addr, value[:size].ljust(size, b'\0'))
            return [0, w[2], addr]
        return None

    def static_buffer(self, index):
        """Address of the static receive buffer at index in the current thread's TLS."""
        return self.m.word(self.current.tls + 0x180 + index * 8 + 4)

    def ipc_dsp(self, header, w):
        name = DSP_COMMANDS.get(header >> 16)
        # the DSP keeps running during the request
        for _ in range(2):
            self.pump()
        handler = getattr(self, 'dsp_' + name, None) if name else None
        return handler(w) if handler else None

    def dsp_LoadComponent(self, w):
        size, addr = w[0], w[4]
        self.loaded = True # firmware is not executed, the emulated DSP answers
        return [0, 1, (size << 4) | 0xA, addr]

    def dsp_RegisterInterruptEvents(self, w):
        self.interrupts[(w[0], w[1])] = w[3] if w[3] else None
        return [0]

    def dsp_GetSemaphoreEventHandle(self, w):
        if self.semaphore_event is None:
            self.semaphore_event = self.handle('event', {'signaled': False, 'reset': 0})
        return [0, 0, self.semaphore_event]

    def dsp_SetSemaphoreMask(self, w):
        return [0]

    def dsp_SetSemaphore(self, w):
        return [0]

    def dsp_ConvertProcessAddressFromDspDram(self, w):
        return [0, DSP_RAM + 0x40000 + w[0] * 2]

    def dsp_FlushDataCache(self, w):
        return [0]

    dsp_InvalidateDataCache = dsp_FlushDataCache

    def dsp_GetHeadphoneStatus(self, w):
        return [0, 0]

    def dsp_RecvDataIsReady(self, w):
        return [0, 1]

    def dsp_RecvData(self, w):
        return [0, 1]

    def dsp_GetPipeReadableSize(self, w):
        return [0, len(self.pipes.get(w[0], b''))]

    def dsp_WriteProcessPipe(self, w):
        channel, size, addr = w[0], w[1], w[3]
        data = self.m.read(addr, size)
        if channel == 2 and size >= 4:
            state = data[0]
            if state in (0, 2): # initialize or wake up, the structure addresses go back on the pipe
                self.pipes[2] = self.pipes.get(2, b'') + struct.pack(f'<{1 + len(STRUCTURES)}H', len(STRUCTURES), *STRUCTURES)
                self.structures = list(STRUCTURES)
                self.dsp.on = True
                self.signal_interrupt(2, 2)
            elif state in (1, 3):
                self.dsp.on = False
        return [0]

    def dsp_ReadPipeIfPossible(self, w):
        channel, size = w[0], w[2] & 0xFFFF
        data = self.pipes.get(channel, b'')
        out, self.pipes[channel] = data[:size], data[size:]
        buf = self.static_buffer(0)
        self.m.write(buf, out)
        return [0, len(out), (len(out) << 14) | 2, buf]

def boot(image, log=None, steps=6):
    """Console after the first startup calls of the image have run."""
    p = Console(image, log)
    code = image.code
    for i in range(steps):
        w = struct.unpack_from('<I', code, i * 4)[0]
        imm = w & 0xFFFFFF
        if imm & 0x800000:
            imm -= 1 << 24
        target = BASE + i * 4 + 8 + imm * 4
        if w >> 28 == 0xF: # blx, Thumb target with the H bit
            target = (target + ((w >> 24) & 1) * 2) | 1
        p.call(target, limit=150_000_000)
    return p
