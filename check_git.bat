@echo off
git status
echo.
echo ===== Git Log =====
git log --oneline -5
echo.
echo ===== Files in staging =====
git diff --cached --name-only
pause
