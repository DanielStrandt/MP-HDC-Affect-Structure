@echo off
pushd "%~dp0"
python -B "%~dp0demo.py"
set "rc=%errorlevel%"
popd
exit /b %rc%
