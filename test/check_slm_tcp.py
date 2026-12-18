from concurrent.futures import ThreadPoolExecutor
from time import sleep
from check_slm_usb import BASE, SETTINGS
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(BASE))
from usb_scan import TriggerServer, USBScan

from threading import Event
from time import perf_counter_ns
import math
import argparse

def direct_loop(controller, interval, count, stop):
    previous = None
    for step in range(count+1):
        if stop.is_set() or (step and stop.wait(interval)):
            return
        index = step % 2
        with controller.lock:
            start = perf_counter_ns()
            try:
                _, slot, duration = controller.select(index, triggered=True)
            except RuntimeError as error:
                elapsed = (perf_counter_ns() - start)/1e6
                raise SystemExit(f'Step {step}, index {index}, select elapsed {elapsed:.3f} ms: {error}') from error
        gap = 'initial' if previous is None else f'gap {(start-previous)/1e6:.3f} ms'
        print(f'Step {step}, index {index}, {gap}, DLL {duration/1e6:.3f} ms')
        previous = start

def main():
    """Connect and preload on one worker, then serve selections on TCP threads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct', action='store_true', help='Run the USB backend without TCP.')
    parser.add_argument('--interval', type=float, help='Direct mode delay in seconds (default 0.1).')
    parser.add_argument('--count', type=int, help='Direct mode switches (default 100).')
    args = parser.parse_args()
    if not args.direct and (args.interval is not None or args.count is not None):
        parser.error('For TCP set interval and count on the sender.')
    interval = 0.1 if args.interval is None else args.interval
    count_switches = 100 if args.count is None else args.count
    if not math.isfinite(interval) or interval < 0 or count_switches < 1:
        parser.error('Use a nonnegative finite interval and positive count.')
    slots = SETTINGS['slots']
    if args.direct and len(slots) < 2:
        parser.error('Direct mode needs two uploaded slots.')
    count, index = SETTINGS['connected_devices'], SETTINGS['device_index']
    if args.direct and len(slots) < 2:
        parser.error('Direct mode requires two slots')
    if not slots or len(slots) != len(SETTINGS['images']):
        raise ValueError('Provide one slot per image')
    if list(slots) != list(range(slots[0], slots[0] + len(slots))):
        raise ValueError('The GUI backend requires consecutive ascending slots')
    controller = USBScan()
    listener = TriggerServer(controller)
    paths = [BASE / path for path in SETTINGS['images']]
    directory = BASE / SETTINGS['dll_directory']
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            state = worker.submit(controller.connect, directory, count, index).result()
            print('Connected SLM:', state['serial'], 'DLL directory:', directory.resolve())
            worker.submit(controller.preload, paths, slots[0]).result()
            if args.direct:
                stop = Event()
                with ThreadPoolExecutor(max_workers=1) as handler:
                    controller.arm()
                    try:
                        result = handler.submit(direct_loop, controller, interval, count_switches, stop)
                        while not result.done():
                            sleep(0.05)
                        result.result()
                    finally:
                        stop.set()
                        with controller.lock:
                            controller.armed = False
                return
            listener.start('127.0.0.1', 5555)
            print(f'Uploaded slots {slots}. Listening on 127.0.0.1:5555. Ctrl+C to stop.', flush=True)
            while True:
                sleep(0.2)
        except KeyboardInterrupt:
            print('Stopping local listener.')
            print('Stopping test.')
        finally:
            listener.stop()
            worker.submit(controller.close).result()

if __name__ == '__main__':
    main()
