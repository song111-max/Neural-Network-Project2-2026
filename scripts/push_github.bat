@echo off
REM GitHub push helper — run AFTER creating empty repo on GitHub:
REM https://github.com/new  -> Neural-Network-Project2-2026 (Public, no README)

cd /d "%~dp0.."
git branch -M main
git remote remove origin 2>nul
git remote add origin https://github.com/song111-max/Neural-Network-Project2-2026.git
git push -u origin main
pause
