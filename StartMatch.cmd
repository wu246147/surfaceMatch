@echo off
setlocal
cd /d "%~dp0"
set "PATH=D:\opencv4.10.0\opencv\build\x64\vc16\bin;D:\Program Files\PCL 1.12.1\3rdParty\Boost\lib;D:\Program Files\PCL 1.12.1\3rdParty\FLANN\bin;%PATH%"
"build-gpu\Release\rgbd_match_gui.exe" %*
