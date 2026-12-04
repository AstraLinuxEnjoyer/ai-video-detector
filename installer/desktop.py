"""Installed entry point. --check validates the bundle without starting TRACE."""
import argparse
import json
import os
import sys
import threading
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--check-models', action='store_true')
    parser.add_argument('--port', type=int, default=8787)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.environ['TRACE_DEVICE'] = 'cpu'
    os.environ.setdefault('TRACE_DATA_DIR', str(Path(os.environ['LOCALAPPDATA']) / 'TRACE'))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    os.chdir(root)
    from demo.runtime import configure_tools, runtime_directory
    configure_tools()
    from demo.check_runtime import check_runtime
    result = check_runtime()
    if result['status'] != 'ready':
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 2
    if args.check_models:
        from demo.inference import Detector
        from demo.spectral import SpectralDetector
        import torch
        import torchvision
        detector = Detector()
        spectrum = SpectralDetector()
        # Exercise the native torchvision extension, without reading a user video.
        torchvision.ops.nms(torch.tensor([[0., 0., 2., 2.]]), torch.tensor([.5]), .5)
        result['loaded_models'] = detector.describe()
        result['loaded_spectral'] = spectrum.info
    if args.check or args.check_models:
        result['python'] = sys.version
        result['root'] = str(root)
        result['data_directory'] = str(runtime_directory())
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    if not 1024 <= args.port <= 65535:
        parser.error('Invalid localhost port')
    runtime_directory().mkdir(parents=True, exist_ok=True)
    import uvicorn
    from demo.app import app
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port,
                                         log_level='info', log_config=None))

    def control():
        # The tray owns stdin. Closing the tray or its pipe requests a clean stop.
        sys.stdin.readline()
        server.should_exit = True

    threading.Thread(target=control, name='trace-desktop-control', daemon=True).start()
    server.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
