@echo off
python -B "%~dp0mphdc.py" --smoke
exit /b %errorlevel%
