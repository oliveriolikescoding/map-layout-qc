@echo off
rem 薄壳：把参数原样转给 run.ps1，避免每次手打 pwsh -File
pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
