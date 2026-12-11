"""Minimal Hamamatsu X15213 USB test. Edit SETTINGS, then run this file.

Requires matching 64-bit stdcall hpkSLMdaLV.dll and hpkSLMda.dll, plus the
vendor runtime and USB driver. BMPs must already be LUT-encoded grayscale.
Uploads overwrite the configured volatile frame-memory slots.
"""
import ctypes as ct
import os
from pathlib import Path
from time import sleep

import numpy as np
from PIL import Image


BASE = Path(__file__).resolve().parent
SETTINGS = {
    'dll_directory': 'usb_scan/DLL',  # Relative to this script; contains both vendor DLLs.
    'images': ['path/to/image_A.bmp', 'path/to/image_B.bmp'],
    'slots': [0, 1],  # These controller slots will be overwritten by the test.
    'connected_devices': 1,  # SDK requires the number of USB-connected controllers.
    'device_index': 0,       # Index in the returned USB board-ID list.
    'readback_directory': '../results/usb_slm_test',
    'readback_delay_s': 0.1,
}
SHAPE = (1024, 1272)  # Active rows, columns. USB uses the active 1272 columns.
U8, U32, I32 = ct.c_uint8, ct.c_uint32, ct.c_int32
P8 = ct.POINTER(U8)


def load_library(directory):
    """Load the vendor stdcall wrapper with its dependency folder in the search path."""
    if os.name != 'nt' or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError('Use 64-bit Python on Windows with these DLLs')
    directory = directory.resolve(strict=True)
    for name in ('hpkSLMda.dll', 'hpkSLMdaLV.dll'):
        if not (directory/name).is_file():
            raise FileNotFoundError(directory/name)
    handle = os.add_dll_directory(str(directory))
    try:
        dll = ct.WinDLL(str(directory/'hpkSLMdaLV.dll'))
    except OSError:
        handle.close()
        raise
    signatures = {
        'Open_Dev': ([P8, I32], I32),
        'Close_Dev': ([P8, I32], I32),
        'Check_HeadSerial': ([U8, ct.POINTER(ct.c_char), I32], I32),
        'Mode_Check': ([U8, ct.POINTER(U32)], I32),
        'Mode_Select': ([U8, U8], I32),
        'Reboot': ([U8], None),
        'Write_FMemArray': ([U8, P8, I32, U32, U32, U32], I32),
        'Change_DispSlot': ([U8, U32], I32),
        'Check_Disp_IMG': ([U8, U32, U32, U32, P8], I32),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(dll, name)
        function.argtypes, function.restype = arguments, result
    return dll, handle  # Keep the search-path handle alive while the DLL is in use.


def check(result, operation):
    """SDK functions return 1 on success, except Open_Dev which returns a count."""
    if result != 1:
        raise RuntimeError(f'{operation} failed with SDK status {result}')


def read_image(path):
    """Read encoded bytes, removing the eight unused display columns when present."""
    with Image.open(path) as image:
        frame = np.array(image)
    if frame.shape == (1024, 1280):
        frame = frame[:, :1272]
    if frame.dtype != np.uint8 or frame.shape != SHAPE:
        raise ValueError(f'{path}: expected uint8 grayscale shape {SHAPE}, got {frame.shape}/{frame.dtype}')
    return np.ascontiguousarray(frame)


def main():
    """Run the USB connection, upload, and interactive display test.

    SETTINGS pairs each image path with a controller slot. Paths are relative to
    BASE unless absolute. Images are already encoded grayscale, so no LUT or
    phase conversion is applied here. Uploading replaces the contents of those
    volatile slots; subsequent selections reuse the uploaded bytes.

    A DVI-to-USB change requires a controller reboot and a second script run.
    In USB mode, the terminal accepts slot numbers until the user enters q.
    Readback checks controller image data, not the settled optical wavefront.
    """
    # Validate the slot-to-file mapping before connecting. Duplicate slot numbers
    # would cause a later upload to replace an earlier image in the same test.
    slots = SETTINGS['slots']
    if (len(slots) != len(SETTINGS['images']) or not slots or len(set(slots)) != len(slots)
            or any(type(slot) is not int or not 0 <= slot <= 818 for slot in slots)):
        raise ValueError('Provide one distinct slot in 0..818 for each image')
    count, index = SETTINGS['connected_devices'], SETTINGS['device_index']
    if count < 1 or not 0 <= index < count:
        raise ValueError('Check connected_devices and device_index')
    # Load the stdcall wrapper and retain its DLL search-path handle. Both vendor
    # DLLs must be in dll_directory (usb_scan/DLL by default).
    library, search_path = load_library(BASE/SETTINGS['dll_directory'])
    # Open_Dev fills this uint8 array with USB board IDs and returns a device
    # count. These IDs are unrelated to Windows display/screen indices.
    ids = (U8*count)()
    opened = library.Open_Dev(ids, count)
    rebooted = False
    try:
        if opened <= 0:
            raise RuntimeError('No USB SLM connected. Check power, USB cable, vendor driver and runtime.')
        if opened != count:
            raise RuntimeError(f'Configured {count} controllers but SDK reported {opened}; correct the setting')
        print('USB board IDs:', list(ids))
        # device_index selects an entry in the returned list. The head serial
        # read below identifies the physical SLM chosen by that entry.
        board = ids[index]
        # The SDK requires an 11-byte serial buffer, including its terminator.
        serial = ct.create_string_buffer(11)
        check(library.Check_HeadSerial(board, serial, 11), 'Check_HeadSerial')
        print('Connected SLM:', serial.value.decode('ascii', errors='replace'))
        
        # Pass a pointer so Mode_Check can write its output into this uint32.
        # Frame-memory slot control requires mode 1 (USB/Trigger).
        mode = U32()
        check(library.Mode_Check(board, ct.byref(mode)), 'Mode_Check')
        print('Current mode:', {0: 'DVI', 1: 'USB/Trigger'}.get(mode.value, mode.value))
        if mode.value == 0:
            # Mode_Select records the new mode; Reboot activates it and breaks
            # the USB connection. Return now and reopen after re-enumeration.
            if input('Switch to USB mode and reboot the controller? [y/N] ').strip().lower() == 'y':
                check(library.Mode_Select(board, 1), 'Mode_Select')
                library.Reboot(board)
                rebooted = True
                print('Wait for USB reconnection, then run this script again to upload.')
            return
        if mode.value != 1:
            raise RuntimeError(f'Unexpected controller mode {mode.value}')
        # Read and validate all files before uploading any of them. Keeping the
        # contiguous arrays alive also keeps the pointers valid during each call.
        images = {slot: read_image(BASE/path) for slot, path in zip(slots, SETTINGS['images'])}
        print('Uploading into slots:', slots)
        for slot, frame in images.items():
            # Arguments: board ID, byte pointer, number of bytes, width, height,
            # destination slot. NumPy shape is (height, width), hence [1], [0].
            check(library.Write_FMemArray(board, frame.ctypes.data_as(P8), frame.size,
                                          SHAPE[1], SHAPE[0], slot), 'Write_FMemArray')
            print(f'Loaded slot {slot}')
        output = BASE/SETTINGS['readback_directory']
        output.mkdir(parents=True, exist_ok=True)
        while True:
            choice = input(f'Select a slot {slots}, or q to quit: ').strip()
            if choice.lower() == 'q':
                break
            if not choice.isdigit() or int(choice) not in images:
                print('Choose one of the uploaded slots.')
                continue
            slot = int(choice)
            # This sends only a slot-selection command. No image bytes are
            # transferred again when switching between the preloaded slots.
            check(library.Change_DispSlot(board, slot), 'Change_DispSlot')
            # Delay before checking controller readback. This setting is not a
            # measurement of the liquid crystal's optical settling time.
            sleep(SETTINGS['readback_delay_s'])
            # Allocate a writable output buffer for the SDK. Successful readback
            # should match the original encoded bytes at every active pixel.
            actual = np.empty(SHAPE, dtype=np.uint8)
            check(library.Check_Disp_IMG(board, actual.size, SHAPE[1], SHAPE[0],
                                        actual.ctypes.data_as(P8)), 'Check_Disp_IMG')
            # Repeated checks of the same slot replace its previous readback BMP.
            Image.fromarray(actual).save(output/f'slot_{slot}_readback.bmp')
            print(f'Displaying slot {slot}; exact byte readback match: {np.array_equal(actual, images[slot])}')
    finally:
        # Close a successfully opened connection even if upload/display fails.
        # After Reboot the original connection is invalid, so skip Close_Dev.
        try:
            if opened == count and not rebooted:
                check(library.Close_Dev(ids, count), 'Close_Dev')
        finally:
            # Release the dependency search path after USB cleanup.
            search_path.close()


if __name__ == '__main__':
    main()
