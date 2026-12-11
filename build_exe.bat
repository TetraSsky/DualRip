@echo off
pip install -r requirements.txt pyinstaller || goto :fail
python tools\build_core.py || goto :fail
pyinstaller dualrip.spec --noconfirm || goto :fail
cargo build --release -p dualrip-cli --manifest-path rust\Cargo.toml || goto :fail
copy /y rust\target\release\DualRip-cli.exe dist\DualRip-cli.exe >nul || goto :fail
echo.
echo Build done: dist\DualRip.exe and dist\DualRip-cli.exe
pause
exit /b 0
:fail
echo.
echo Build failed
pause
exit /b 1
