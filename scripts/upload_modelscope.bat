@echo off
REM ModelScope upload — run AFTER: ms login  (get token at modelscope.cn/my/access/token)

cd /d "%~dp0.."
set PATH=%APPDATA%\Python\Python313\Scripts;%PATH%
pip install modelscope-hub -q
ms login
python scripts\upload_modelscope.py
pause
