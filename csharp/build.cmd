@echo off
setlocal
cd /d "%~dp0.."
if not defined PCL_ROOT set "PCL_ROOT=D:\Program Files\PCL 1.12.1"
set "CSC=%windir%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
set "DST=out\SurfaceMatch-x64"
cmake -S . -B build-csharp -G "Visual Studio 17 2022" -A x64 -T v142 -DSURFACE_MATCH_CUDA=OFF "-DPCL_DIR=%PCL_ROOT%\cmake" || exit /b 1
cmake --build build-csharp --config Release --target SurfaceMatchNative || exit /b 1
if not exist "%DST%" mkdir "%DST%"
copy /y build-csharp\Release\SurfaceMatchNative.dll "%DST%\" || exit /b 1
copy /y build-csharp\Release\opencv_*.dll "%DST%\" || exit /b 1
for %%i in (common features filters kdtree octree sample_consensus search) do (
    copy /y "%PCL_ROOT%\bin\pcl_%%i.dll" "%DST%\" || exit /b 1
)
copy /y csharp\*.cs "%DST%\" || exit /b 1
copy /y csharp\README.md "%DST%\" || exit /b 1
"%CSC%" /nologo /platform:x64 /target:library /out:"%DST%\SurfaceMatching.dll" csharp\SurfaceModel.cs || exit /b 1
"%CSC%" /nologo /platform:x64 /r:"%DST%\SurfaceMatching.dll" /out:"%DST%\Demo.exe" csharp\Program.cs || exit /b 1
"%DST%\Demo.exe" || exit /b 1
cd /d "%DST%" || exit /b 1
set "CV_DLLS="
for %%i in (opencv_*.dll) do call set "CV_DLLS=%%CV_DLLS%% %%i"
cmake -E tar cf ..\SurfaceMatch-x64.zip --format=zip -- Demo.exe %CV_DLLS% SurfaceMatching.dll SurfaceMatchNative.dll pcl_common.dll pcl_features.dll pcl_filters.dll pcl_kdtree.dll pcl_octree.dll pcl_sample_consensus.dll pcl_search.dll Program.cs SurfaceModel.cs README.md
exit /b %errorlevel%
