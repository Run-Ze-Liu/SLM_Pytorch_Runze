"""Measure PING and alternating SELECT commands against the SLM USB Scan server."""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns, sleep


def exchange(conn, reader, command):
    """Send one command and time its complete, newline-terminated response."""
    start = perf_counter_ns()
    try:
        conn.sendall(command.encode('ascii') + b'\n')
        reply = reader.readline(1024)
    except OSError as error:
        raise OSError(f'{command}: {error}; the server may already have applied the command') from error
    elapsed = perf_counter_ns() - start
    if not reply.endswith(b'\n'):
        raise ValueError(f'{command}: incomplete reply {reply!r}')
    return reply.decode('ascii').strip(), elapsed


def run(args):
    start = perf_counter_ns()
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as conn:
        connected_ms = (perf_counter_ns() - start) / 1e6
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with conn.makefile('rb') as reader:
            reply, ping_ns = exchange(conn, reader, 'PING')
            if reply != 'PONG':
                raise ValueError(f'Expected PONG from the USB Scan listener, got {reply!r}')
            print(f'Connected in {connected_ms:.3f} ms. PING RTT {ping_ns / 1e6:.3f} ms.', flush=True)

            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', newline='', encoding='utf-8') as output:
                writer = csv.writer(output)
                writer.writerow(('step', 'command', 'index', 'slot', 'rtt_ns', 'dll_call_ns',
                                 'failed_calls_status_ns', 'error'))
                writer.writerow(('', 'PING', '', '', ping_ns, '', '', ''))
                output.flush()
                print(f'Writing {args.output.resolve()}', flush=True)
                rtts, dll_times = [], []
                for step in range(args.count + 1):
                    if step:
                        sleep(args.interval)
                    index = args.indices[step % 2]
                    command = f'SELECT {index}'
                    reply, rtt_ns = exchange(conn, reader, command)
                    response, _, failures = reply.partition('|')
                    if failures:
                        print(f'{command} failed DLL calls (SDK status:ns): {failures}', flush=True)
                    if response.startswith('ERR '):
                        reason = response[4:]
                        writer.writerow((step, command, index, '', rtt_ns, '', failures, reason))
                        output.flush()
                        raise RuntimeError(f'{command}: {reason}')
                    fields = response.split()
                    if len(fields) != 4 or fields[0] != 'OK':
                        raise ValueError(f'{command}: unexpected reply {reply!r}')
                    returned_index, slot, dll_ns = map(int, fields[1:])
                    if returned_index != index or min(slot, dll_ns) < 0:
                        raise ValueError(f'{command}: invalid result {reply!r}')
                    writer.writerow((step, command, index, slot, rtt_ns, dll_ns, failures, ''))
                    output.flush()
                    label = f'Switch {step}' if step else 'Initial selection'
                    details = f'RTT {rtt_ns / 1e6:.3f} ms, DLL {dll_ns / 1e6:.3f} ms'
                    print(f'{label}: index {index}, slot {slot}, {details}', flush=True)
                    if step:
                        rtts.append(rtt_ns / 1e6)
                        dll_times.append(dll_ns / 1e6)

    for label, samples in (('RTT', rtts), ('DLL', dll_times)):
        print(f'{label} (ms): min {min(samples):.3f}, median {median(samples):.3f}, max {max(samples):.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='10.128.11.40')
    parser.add_argument('--port', type=int, default=5555)
    parser.add_argument('--indices', type=int, nargs=2, default=(0, 1), metavar=('A', 'B'))
    parser.add_argument('--count', type=int, default=20, help='Number of switches after selecting A')
    parser.add_argument('--interval', type=float, default=0.2, help='Seconds between selections')
    parser.add_argument('--timeout', type=float, default=15,
                        help='Socket timeout in seconds for connecting, sending, and waiting for a reply (default: 15)')
    parser.add_argument('--legacy', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path,
                        default=Path('trigger') / f'slm_trigger_{datetime.now():%Y%m%d_%H%M%S_%f}.csv')
    args = parser.parse_args()
    if args.count < 1 or len(set(args.indices)) != 2 or min(args.indices) < 0:
        parser.error('Use a positive count and two distinct, nonnegative indices')
    if not (1 <= args.port <= 65535 and math.isfinite(args.timeout) and args.timeout > 0
            and math.isfinite(args.interval) and args.interval >= 0):
        parser.error('Use a valid TCP port, a positive timeout, and a nonnegative interval')
    try:
        run(args)
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted. Completed samples remain in the CSV if it was created.\n')
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'SLM trigger test failed: {error}\n')


if __name__ == '__main__':
    main()
