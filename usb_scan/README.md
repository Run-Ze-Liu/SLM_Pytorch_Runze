# USB Scan

Requires the matching Win64 stdcall `hpkSLMdaLV.dll` and `hpkSLMda.dll`, Hamamatsu
runtime, and USB driver. The default directory is this project's `usb_scan/DLL`;
Browse can select another directory in the USB Scan GUI tab. The
connection is independent of the DVI display backend and identifies a controller
by its returned USB board index and head serial. The existing DVI display window
is closed before opening USB control. Selecting USB mode requires a reboot and
reconnection; preload after reconnecting.

## Upload and manual selection

1. Connect the USB controller. Use Enable USB / Reboot if its mode is DVI, then
   reconnect after the device appears again.
2. Browse to a folder containing encoded grayscale BMPs. Only files directly in
   that folder are included, sorted case-insensitively by filename. Use zero-padded
   names such as `000.bmp`, `001.bmp`. Lexical order puts `10.bmp` before `2.bmp`.
3. Set the first slot and Upload BMPs. Up to 819 active frames fit in slots 0–818.
   Upload overwrites those slots. Files must be uint8 `(1024, 1272)` or
   `(1024, 1280)` with the final eight unused columns removed before USB upload.
   The input is already encoded, so no additional LUT or correction is applied.
4. Choose Manual mode, select a table row, and Display selected, or use Next.

## ARTIQ host software triggers

Select Host trigger (TCP), configure the listen address and port, then Arm
triggers. `0.0.0.0` listens on the computer's interfaces. The ARTIQ host connects
to the SLM computer's actual IP address. Use `127.0.0.1` if both run on the same
computer. The port must be reachable through the SLM computer's firewall.

Each new arm resets NEXT to file index 0. Repeat sequence wraps at the end.
Otherwise NEXT returns an end-of-sequence error after the final file. Re-arm to
restart. SELECT addresses an uploaded list index, not an absolute hardware slot.
Manual selection and upload are disabled while triggers are armed.

The following uses only Python's standard library and runs on the ARTIQ host:

```python
import socket

sock = socket.create_connection(("SLM_COMPUTER_IP", 5555), timeout=5)
sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
reply = sock.makefile("rb")
try:
    # Reuse this connection for the entire experiment.
    for _ in range(3):
        sock.sendall(b"NEXT\n")
        response = reply.readline()
        if not response.startswith(b"OK "):
            raise RuntimeError(response.decode() or "SLM connection closed")
        print(response.decode().strip())
finally:
    reply.close()
    sock.close()
```

Use this host-side code from ARTIQ host execution or an RPC. `NEXT\n` and
`SELECT 0\n` acknowledge as `OK <index> <slot> <DLL_call_ns>`. `PING\n` replies
`PONG\n`. Errors reply `ERR <message>\n`. Commands are ordered on a persistent
connection and serialized across connections. A failed/lost response must be
resolved by the caller before retrying NEXT, since the slot may already have
changed. SELECT can explicitly restore a known index.

On SDK failure the receiver retries the same slot up to three times. A reply
with failed attempts ends in `|status:ns,status:ns,...` before the newline.
Split at `|` before parsing OK or ERR. OK reports the successful DLL call
only. RTT includes all attempts. For example, `OK 1 1 910000|0:820000`
means the first call failed with status 0 and the second succeeded.

The trigger handler calls the SDK directly. Its path has no disk reads, image
uploads, readback, sleeps, camera actions, or Qt event dispatch. GUI status is
polled separately. Acknowledgement and displayed command duration cover the USB
SDK command, not liquid-crystal optical settling. Network/software scheduling
still contributes host-trigger latency. Allow measured optical settling before
starting camera exposure.

Stop triggers closes the listener and client connections. Disconnect USB or
closing the GUI also stops the listener and releases the SDK. Partial failed or
cancelled uploads are invalidated; upload again before selecting a sequence.
