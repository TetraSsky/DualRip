"""Build the dualrip._core module and copy it beside the dualrip package."""

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILT = {'win32': '_core.dll', 'darwin': 'lib_core.dylib'}.get(sys.platform, 'lib_core.so')
TARGET = '_core.pyd' if sys.platform == 'win32' else '_core.abi3.so'

def main():
    """Builds the core module with cargo and copies it into the dualrip package."""
    manifest = os.path.join(ROOT, 'rust', 'Cargo.toml')
    if shutil.which('cargo') is None or not os.path.isfile(manifest):
        print('error: cargo or the Rust sources not found, dualrip._core cannot be built')
        return 1
    subprocess.run(['cargo', 'build', '--release', '-p', 'dualrip-py', '--manifest-path', manifest], check=True)
    target = os.environ.get('CARGO_TARGET_DIR') or os.path.join(ROOT, 'rust', 'target')
    shutil.copy2(os.path.join(target, 'release', BUILT), os.path.join(ROOT, 'dualrip', TARGET))
    print(f'{BUILT} -> dualrip/{TARGET}')
    return 0

if __name__ == '__main__':
    sys.exit(main())
