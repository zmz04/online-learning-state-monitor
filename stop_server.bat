@echo off
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5000"') do (
  taskkill /PID %%a /F
)
echo Server on port 5000 stopped.
pause
