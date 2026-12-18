"""Hamamatsu USB SDK and a persistent TCP software-trigger endpoint.

Protocol (ASCII, one command per line): NEXT, SELECT <zero-based index>, PING.
Replies: OK <index> <slot> <DLL-call-nanoseconds>, PONG, or ERR <message>.
Failed calls append |status:duration_ns pairs, even after recovery.
The first NEXT after arming displays the first file. Acknowledgement means the
SDK call completed; the liquid crystal may still be settling.
"""
import ctypes as ct
import os
from pathlib import Path
import socket
import socketserver
from threading import RLock, Thread
from time import perf_counter_ns

import numpy as np
from PIL import Image


SHAPE = (1024, 1272)
U8, U32, I32 = ct.c_uint8, ct.c_uint32, ct.c_int32
P8 = ct.POINTER(U8)


def bmp_files(folder):
    """List direct-child BMPs in case-insensitive filename order (01 before 02)."""
    folder = Path(folder).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError('Select a BMP folder')
    paths = tuple(sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == '.bmp'),
                         key=lambda p: (p.name.casefold(), p.name)))
    if not paths:
        raise ValueError('No BMP files found in this folder')
    return paths


def _frame(path):
    """Read already encoded 8-bit grayscale and remove optional unused columns."""
    with Image.open(path) as image:
        frame = np.array(image)
    if frame.shape == (SHAPE[0], SHAPE[1]+8):
        frame = frame[:, :SHAPE[1]]
    if frame.shape != SHAPE or frame.dtype != np.uint8:
        raise ValueError(f'{path.name}: expected grayscale uint8 {SHAPE}, got {frame.shape}/{frame.dtype}')
    return np.ascontiguousarray(frame)


def _check(result, operation):
    """SDK command functions return 1 for success."""
    if result != 1:
        raise RuntimeError(f'{operation} returned SDK status {result}')


def _library(directory):
    """Load a matching Win64 stdcall SDK pair and bind the documented signatures."""
    if os.name != 'nt' or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError('USB Scan requires 64-bit Python on Windows')
    directory = Path(directory).resolve(strict=True)
    for name in ('hpkSLMda.dll', 'hpkSLMdaLV.dll'):
        if not (directory/name).is_file():
            raise FileNotFoundError(directory/name)
    handle = os.add_dll_directory(str(directory))
    try:
        dll = ct.WinDLL(str(directory/'hpkSLMdaLV.dll'))
        signatures = {
            'Open_Dev': ([P8, I32], I32), 'Close_Dev': ([P8, I32], I32),
            'Check_HeadSerial': ([U8, ct.POINTER(ct.c_char), I32], I32),
            'Mode_Check': ([U8, ct.POINTER(U32)], I32),
            'Mode_Select': ([U8, U8], I32), 'Reboot': ([U8], None),
            'Write_FMemArray': ([U8, P8, I32, U32, U32, U32], I32),
            'Change_DispSlot': ([U8, U32], I32),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(dll, name)
            function.argtypes, function.restype = arguments, result
        return dll, handle
    except BaseException:
        handle.close()
        raise


class USBScan:
    """Serialize USB access while keeping triggered slot selection independent of Qt."""

    def __init__(self):
        self.lock = RLock()
        self.dll = self.handle = self.ids = self.board = None
        self.serial = ''
        self.mode = None
        self.paths, self.slots = (), ()
        self.current_index, self.next_index = None, 0
        self.armed, self.wrap = False, False
        self.trigger_count, self.command_ns = 0, 0
        self.last_error = ''

    def connect(self, directory, count=1, index=0):
        """Open the requested USB board and report its serial and operating mode."""
        with self.lock:
            if self.dll is not None:
                raise RuntimeError('Disconnect USB before reconnecting')
            if type(count) is not int or count < 1 or not 0 <= index < count:
                raise ValueError('Check controller count and device index')
            dll, handle = _library(directory)
            ids = (U8*count)()
            opened = dll.Open_Dev(ids, count)
            if opened != count:
                if opened > 0:
                    dll.Close_Dev(ids, min(opened, count))
                handle.close()
                raise RuntimeError(f'Expected {count} USB controllers, SDK found {opened}')
            self.dll, self.handle, self.ids, self.board = dll, handle, ids, ids[index]
            try:
                serial = ct.create_string_buffer(11)
                _check(dll.Check_HeadSerial(self.board, serial, 11), 'Check_HeadSerial')
                mode = U32()
                _check(dll.Mode_Check(self.board, ct.byref(mode)), 'Mode_Check')
                self.serial, self.mode = serial.value.decode('ascii', errors='replace'), mode.value
            except BaseException:
                self.close()
                raise
            return self.status()

    def enable_usb(self):
        """Select USB mode and reboot; reconnect after USB re-enumeration completes."""
        with self.lock:
            self._require()
            if self.armed:
                raise RuntimeError('Stop the trigger listener first')
            _check(self.dll.Mode_Select(self.board, 1), 'Mode_Select')
            self.dll.Reboot(self.board)
            self._release()  # Reboot invalidates the SDK connection.

    def _require(self, usb=False):
        if self.dll is None:
            raise RuntimeError('Connect the USB SLM first')
        if usb and self.mode != 1:
            raise RuntimeError('Select USB mode, reboot, then reconnect')

    def preload(self, paths, start_slot=0, progress=None, check_cancel=None):
        """Validate every file, then upload in the supplied frozen order.

        Metadata is invalidated before the first write so a partially failed or
        cancelled upload can never be selected as a complete sequence. Validation
        loads one image at a time to avoid keeping up to 819 images in host RAM.
        """
        paths = tuple(Path(path).resolve(strict=True) for path in paths)
        if not paths or type(start_slot) is not int or start_slot < 0 or start_slot+len(paths) > 819:
            raise ValueError('The sequence must fit in controller slots 0..818')
        with self.lock:
            self._require(usb=True)
            if self.armed:
                raise RuntimeError('Stop the trigger listener before uploading')
            for path in paths:
                if check_cancel:
                    check_cancel()
                _frame(path)
            self.paths, self.slots, self.current_index, self.next_index = (), (), None, 0
            for i, path in enumerate(paths):
                if check_cancel:
                    check_cancel()
                frame = _frame(path)
                _check(self.dll.Write_FMemArray(self.board, frame.ctypes.data_as(P8), frame.size,
                                                SHAPE[1], SHAPE[0], start_slot+i), 'Write_FMemArray')
                if progress:
                    progress(i+1, len(paths), path.name)
            self.paths, self.slots = paths, tuple(range(start_slot, start_slot+len(paths)))
            self.last_error = ''

    def select(self, index, *, triggered=False, failures=None):
        """Retry the same slot up to three times. Only success advances the sequence."""
        with self.lock:
            self._require(usb=True)
            if self.armed != triggered:
                raise RuntimeError('Use the active manual/trigger control mode')
            if type(index) is not int or not 0 <= index < len(self.slots):
                raise ValueError('Sequence index is outside the uploaded file list')
            slot = self.slots[index]
            self.last_error = ''
            for attempt in range(4):
                start = perf_counter_ns()
                status = self.dll.Change_DispSlot(self.board, slot)
                self.command_ns = perf_counter_ns() - start
                if status == 1:
                    break
                if failures is not None:
                    failures.append((status, self.command_ns))
                if attempt == 3:
                    _check(status, 'Change_DispSlot')
            self.current_index, self.next_index = index, index+1
            self.trigger_count += int(triggered)
            return index, slot, self.command_ns

    def advance(self, *, triggered=False, failures=None):
        """Select the next file, optionally wrapping at the end of the uploaded sequence."""
        with self.lock:
            index = self.next_index
            if self.slots and index == len(self.slots) and self.wrap:
                index = 0
            if index >= len(self.slots):
                raise RuntimeError('End of sequence; arm again to restart or enable Repeat')
            return self.select(index, triggered=triggered, failures=failures)

    def arm(self, repeat=False):
        """Reset NEXT to the first uploaded file before starting the trigger listener."""
        with self.lock:
            self._require(usb=True)
            if not self.slots or self.armed:
                raise RuntimeError('Upload a sequence and stop any existing trigger listener first')
            self.last_error = ''
            self.armed, self.wrap, self.next_index, self.trigger_count = True, bool(repeat), 0, 0

    def status(self):
        """Return a consistent snapshot for GUI polling outside the trigger path."""
        with self.lock:
            return dict(connected=self.dll is not None, serial=self.serial, mode=self.mode,
                        count=len(self.slots), current_index=self.current_index, next_index=self.next_index,
                        armed=self.armed, triggers=self.trigger_count, command_ns=self.command_ns,
                        last_error=self.last_error)

    def _release(self):
        if self.handle is not None:
            self.handle.close()
        self.dll = self.handle = self.ids = self.board = None
        self.mode, self.serial = None, ''
        self.paths, self.slots, self.current_index, self.next_index = (), (), None, 0

    def close(self):
        """Release USB after the trigger listener has stopped."""
        with self.lock:
            if self.armed:
                raise RuntimeError('Stop the trigger listener before disconnecting USB')
            if self.dll is not None:
                _check(self.dll.Close_Dev(self.ids, len(self.ids)), 'Close_Dev')
                self._release()


class _TriggerHandler(socketserver.StreamRequestHandler):
    """Read persistent newline commands and acknowledge only after the SDK returns."""

    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        controller = self.server.controller
        while not self.server.stopping.is_set():
            try:
                command = self.rfile.readline(129)
            except OSError:
                return  # Stop or a client reset can interrupt a blocked read.
            if not command:
                return
            if len(command) > 128:
                try:
                    self.wfile.write(b'ERR command too long\n')
                except OSError:
                    pass
                return
            failures = []
            try:
                words = command.decode('ascii').strip().split()
                if words == ['PING']:
                    try:
                        self.wfile.write(b'PONG\n')
                    except OSError:
                        return
                    continue
                with controller.lock:
                    if self.server.stopping.is_set():
                        return
                    if words == ['NEXT']:
                        result = controller.advance(triggered=True, failures=failures)
                    elif len(words) == 2 and words[0] in ('SELECT', 'SELECT_TIMED'):
                        result = controller.select(int(words[1]), triggered=True, failures=failures)
                    else:
                        raise ValueError('Expected NEXT, SELECT <index>, SELECT_TIMED <index>, or PING')
                response = f'OK {result[0]} {result[1]} {result[2]}'
            except Exception as error:
                with controller.lock:
                    controller.last_error = str(error)
                response = 'ERR '+str(error).replace('\n', ' ')
            if failures:
                response += '|' + ','.join(f'{status}:{ns}' for status, ns in failures)
            response += '\n'
            try:
                self.wfile.write(response.encode('ascii', errors='replace'))
            except OSError:
                return  # A client may disconnect while its USB command is executing.


class _TCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def process_request(self, request, client_address):
        with self.clients_lock:
            if self.stopping.is_set():
                request.close()
                return
            self.clients.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        with self.clients_lock:
            self.clients.discard(request)
        super().shutdown_request(request)


class TriggerServer:
    """Run direct USB commands on TCP handler threads, with no GUI-event dependency."""

    def __init__(self, controller):
        self.controller = controller
        self.server = self.thread = None

    def start(self, host='127.0.0.1', port=5555, repeat=False):
        """Bind before arming, then accept persistent connections from the ARTIQ host."""
        from threading import Event, Lock
        if self.server is not None:
            raise RuntimeError('Trigger listener is already running')
        server = _TCPServer((host, port), _TriggerHandler)
        server.controller = self.controller
        server.stopping, server.clients_lock, server.clients = Event(), Lock(), set()
        try:
            self.controller.arm(repeat)
            thread = Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
            thread.start()
        except BaseException:
            server.server_close()
            with self.controller.lock:
                self.controller.armed = False
            raise
        self.server, self.thread = server, thread
        return server.server_address

    def stop(self):
        """Disarm first, close existing clients, then shut down the listener."""
        server = self.server
        if server is None:
            return
        with self.controller.lock:
            self.controller.armed = False
        server.stopping.set()
        with server.clients_lock:
            for client in tuple(server.clients):
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                client.close()
        server.shutdown()
        self.thread.join()
        server.server_close()
        self.server = self.thread = None
