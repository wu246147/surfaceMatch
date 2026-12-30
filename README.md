# 单帧 RGB-D 物体位姿匹配（C++）

项目包含两个入口：`rgbd_match_gui` 使用 PLY 模型与场景点云或带内参的 RGB-D 图像进行几何配准；`rgbd_surface_match` 是使用两组 RGB-D 图像的命令行原型。两者都输出模板坐标系到场景相机坐标系的刚体变换 `T_scene_from_model`，但输出单位不同，使用时不要混淆。

## Qt 点云测试界面

在“匹配算法”中选择 FPFH、PPF、多视角模板或几何基元。切换算法后点击“查找模型”会按需重建缓存。批处理对应 `--algorithm fpfh|ppf|multiview|primitive`。C# WPF 示例支持 ppf、多视角模板和几何基元，切换后需重新建模。

- **多视角模板**先用主平面校正观察方向，缺少稳定平面时使用原坐标轴。从正反面和四个侧面按角度步长旋转模板，逐帧生成正交占用图，用归一化相关峰和深度差中位数恢复位姿。适合轮廓清晰的目标，六个方向不能覆盖全部空间姿态。减小角度步长会增加耗时。
- **几何基元**在主平面上提取近圆孔，按孔径和孔距匹配有向孔对，同时比较外轮廓最小包围矩形。适合有明显孔位或完整外框的平面件。若背景平面占优，请先裁剪场景。对称外框可能产生多个方向，缺少匹配基元时会报告失败。
- 两者共用 PPF 参数页中的精配准最大对应距离、候选数、Huber 尺度和 CUDA 选项。模板和场景点对采样上限仅用于 PPF。批处理沿用 `--ppf-angle`（多视角建议 5 至 45 度）、`--ppf-distance`、`--ppf-candidates`、`--ppf-robust-scale`、`--ppf-gpu`。CUDA 仅用于公共评分和精配准中的最近邻查询。覆盖率高仍需核对孔位及方向。

### 直接使用 PLY 场景

双击项目根目录的 StartMatch.cmd 启动本机 Release 版。将“场景来源”切换为“直接读取 PLY 点云”，选择毫米制 XYZ 模型和场景。0831 数据使用根目录的 model_0_0_0_0831.ply 和时间目录中的 3D.ply。选择 PPF + GICP + RICP，点击“查找模型（Find）”。无需 RGB、深度图、深度范围或内参。只显示三维结果，不生成 overlay.png，建议为每次测试选择独立输出目录，避免混用历史结果。

勾选“按 Z 范围过滤 PLY”后，程序在体素化前按场景坐标系的最小、最大 Z（毫米，包含两端）裁剪。默认关闭，开关随配置保存。与深度图共用上下限，切换项目时请核对范围。批处理同时传入 --z-min 2000 --z-max 2600 可启用 A 柱示例范围，省略两项则不裁剪。若只指定一端，另一端采用默认值（最小 1900、最大 2700）。

对照全分辨率 PLY 与同帧深度图时，将深度图像素采样步长设为 1，并保持 Z 范围、模型和匹配参数一致。PPF 得分为精配准模板点中，在指定对应距离内找到场景近邻的比例，受场景采样密度影响。

单帧批处理用 --scene-ply 指定完整路径。与 --frames 同用时，程序按子目录固定读取 3D.ply。例如在项目目录及已配置运行库的 PowerShell 中运行

~~~powershell
$d = 'E:\data\S\S_3d\zhanting\0831'
.\build-gpu\Release\rgbd_match_gui.exe --batch --frames $d --scene-ply 3D.ply --model "$d\model_0_0_0_0831.ply" --algorithm ppf --output out/0831-ply
~~~

### RGB-D 场景


`rgbd_match_gui` 已预填本次提供的内参、PLY 模型以及 `2D.bmp`、`Depth.tiff` 路径。也可以在界面中浏览选择自己的文件。输入要求如下：

- 场景 RGB 和深度图必须逐像素对齐，且尺寸相同；深度图为单通道 16 位 TIFF 或 PNG。
- 内参文本包含 `fx`、`fy`、`cx`、`cy`；PLY 模型点坐标和界面中所有距离参数均使用毫米。
- `ratio_z` 是每个原始深度值对应的毫米数。本次数据为 `0.1`。例如原始深度值 `22000` 表示 `2200 mm`。
- 点云生成参数包含深度范围、像素采样步长和体素边长。范围外的场景深度不会进入匹配点云。像素采样步长只控制反投影密度，不直接属于 FPFH 参数。体素边长用于降采样，也联动 FPFH：法线半径为 `max(3 × 体素边长, 12 mm)`，特征半径为 `max(6 × 体素边长, 25 mm)`，全局搜索对应距离为 `2.5 × 体素边长`；这些派生值会显示在界面匹配参数区。
- 点云匹配参数包含 **ICP 最大对应距离**和全局搜索迭代数。最大对应距离同时用于 ICP 和最终内点统计；全局 RANSAC 的距离阈值另按体素边长计算。

界面提供两种匹配模式，独立参数框随下拉框切换，并在配置文件中分别保存。
- **FPFH + ICP**：沿用原有 ICP 与 FPFH/RANSAC 全局候选搜索。
- **PPF + GICP + RICP**：粗体素用于模板点对特征建立、全局位姿投票、候选筛选及 GICP；采用最大 2 mm 的细体素、最多 30000 个模板点和 60000 个场景点，执行 Huber 加权点到面鲁棒 ICP。
- 新算法的参数包括精配准最大对应距离、PPF 角度步长、模板和场景抽样点数上限、候选数量及 Huber 损失尺度。默认分别为 35 mm、15°、450、2000、4、4 mm。PPF 参数框中的“GPU 加速（CUDA）”可切换 CUDA 最近邻搜索，默认关闭。GPU 模式加速全局候选评分以及粗细点云的 RICP 最近邻查询，PPF 特征投票、PCL GICP、法向计算和双精度法方程求解仍在 CPU 执行。

**创建模型（Create）** 和 **查找模型（Find）** 在后台串行运行。创建只需要模板和建模参数，查找还需要当前场景，仅图像模式需要相机内参。

1. 选择算法和 PLY 模板，调整体素边长。PPF 模式下再设置模板采样上限及角度步长。点击“创建模型（Create）”可强制重新加载模板、过滤无效点并生成降采样点云。PPF 模式预计算模板法向、参考坐标系、点对索引和 GICP 源协方差，FPFH 模式预计算模板描述子。
2. 选择场景 RGB 和深度图，点击“查找模型（Find）”。同一窗口连续查找会复用内存中的模板，计时栏标明“创建模型”或“复用模型”。首次查找、模板文件路径或大小及修改时间变化、切换算法或变更建模参数时自动创建。FPFH 直接查找仅在全局搜索用到描述子时补算一次。
3. 候选数、场景采样上限、精配准参数及 CPU/GPU 切换均可复用 PPF 模型。每帧独立投票搜索。关闭窗口后释放模型。如果外部工具修改了模板内容且保留原文件大小和时间，请手动重新创建。

批处理可使用 `--batch --frames <采集根目录> --model <模板.ply> --intrinsics <内参.txt> --algorithm ppf --output <输出根目录>`。每次进程只创建一次，按名称逐个读取采集子目录中的 `2D.bmp` 和 `Depth.tiff`。每帧输出保存至对应子目录，`pose.json` 的 `model_reused` 和 `model_prepare_ms` 分别表示模板复用状态与准备耗时（毫秒）。

查找完成后显示三个页签：

1. **3D 点云**：红色是场景点云，绿色是变换后的模板点云。左键拖动旋转，滚轮缩放，可保存当前视角。
2. **2D 图像**：滚轮缩放、左键拖动平移；单击显示原图像素坐标和 RGB 值。
3. **深度图**：滚轮缩放、左键拖动平移；单击显示原始深度、毫米值和反投影后的 XYZ 坐标。

任一路径、点云生成参数、两种算法的独立参数或算法选择发生变化后，程序会在约 350 毫秒空闲时自动写入 `%LOCALAPPDATA%\SurfaceMatch\RgbdMatchTester\settings.ini`；开始匹配和正常关闭时会立即保存尚未写入的修改，下次启动自动恢复。CPU 版本暂时无法使用 GPU 时，也会保留上次保存的 GPU 选择，之后运行 CUDA 版本仍可恢复。界面会显示总耗时及“读取数据、生成点云、点云匹配、保存结果”各阶段耗时，单位毫秒。

匹配完成后，耗时栏下方还显示模板和场景的点数：模型 PLY 有效点、深度图按像素步长及深度范围筛选后的场景点、粗体素降采样后的点数、随机限点后的粗匹配点数，以及精体素降采样和限点后的精配准点数。每组数量的顺序都是“模板 / 场景”。PPF 模式的粗体素采用界面设置，精体素为 `min(界面体素边长, 2 mm)`；粗匹配最多保留模板 `7000` 点、场景 `12000` 点，精配准最多保留模板 `30000` 点、场景 `60000` 点。`pose.json` 同时记录这些数量和粗细体素尺寸。

输出目录包含 `scene_cloud.ply`（降采样后的场景点云）、`aligned_model.ply`、`overlay.png` 和 `pose.json`；界面运行时还会保存 `pointcloud_view.png`，批量模式不会生成这张界面截图。`pose.json` 的平移单位为毫米；`processing_time_ms` 不包含保存文件时间。`quality_accepted` 的初筛条件是内点比例至少 `0.6`，且内点 RMSE 不超过 ICP 最大对应距离的一半；仍需查看叠图确认目标位置。

当前真实样本在默认深度范围 `1900–2700 mm` 下得到候选位姿，但内点比例约为 `0.337`，**没有通过初筛**。把范围调整为 `2500–3000 mm`、像素采样步长设为 `1`、体素边长设为 `2 mm` 后，一次测试的内点比例约为 `0.988`、RMSE 约 `8.46 mm`，叠图中绿色模板点目测覆盖了目标物体。仍需使用已知位姿样本验证精度，不能只靠单帧内点比例决定机器人动作。

## RGB-D 命令行原型

`rgbd_surface_match` 输入一张模板 RGB 图及其对齐的深度图，以及一张场景 RGB 图及其对齐的深度图。它使用 OpenCV 的 SIFT 特征和 `solvePnPRansac` 得到初始位姿，再用场景深度做投影式点到面 ICP 精修。它适合有可重复纹理、两帧能看到相同表面的物体。它没有纯几何全局搜索、多实例搜索或图像边缘联合优化。

### 输入要求

- RGB 与深度图必须在**同一像素网格**上对齐。提供这个网格的内参 `fx, fy, cx, cy`。若模板和场景内参不同，可用 `--scene-fx/fy/cx/cy` 覆盖场景内参。
- 图像应已去畸变；程序不会自行处理镜头畸变。
- 深度图可为单通道 `uint16` PNG 或 `float32` 图像。`--depth-scale` 是“每个存储单位对应多少米”：16 位毫米图用默认值 `0.001`，以米存储的浮点图用 `1.0`。
- 强烈建议提供模板物体掩码 `--model-mask`，白色为物体。若缺省，所有有效深度（包括背景）都会被视为模板的一部分。`--scene-mask` 可用于限制场景搜索区域。
- 单张模板深度图只记录拍摄时可见的表面；背面、严重遮挡或显著不同的视角需要补充模板视角或几何模型。

## 编译

需要 C++17、OpenCV ≥ 4.4、Qt 5.15 Widgets/Concurrent 和 PCL ≥ 1.12。当前 CMake 配置会同时查找 Qt 与 PCL，即使只构建命令行原型也需要这两个包。本项目**不要求 opencv_contrib**。

在已配置 MSVC 的开发者命令提示符中：

```powershell
cmake -S . -B build-gui -G "Visual Studio 17 2022" -T v142 `
  -DCMAKE_PREFIX_PATH="D:/Qt/5.15.2/msvc2019_64" `
  -DOpenCV_DIR="D:/opencv4.10.0/opencv/build/x64/vc16/lib"
cmake --build build-gui --config Release --target rgbd_match_gui rgbd_surface_match
```

在这台电脑上使用 Qt Creator 的 `Desktop Qt 5.15.2 MSVC2019 64bit` Kit 时，项目会自动尝试本机安装的 OpenCV、Qt 和 PCL 路径。如果安装在其他目录，请在 Qt Creator 的「项目 → 构建设置 → CMake」中设置相应的 `OpenCV_DIR`、`CMAKE_PREFIX_PATH` 或 `PCL_DIR`，然后重新配置项目。

若使用 Visual Studio 生成器，可执行文件位于 `build-gui/Release/`；使用 Ninja 时位于构建目录。Qt Creator 可直接运行 `rgbd_match_gui`。命令行启动 GUI 前需将 OpenCV、Qt、PCL 及其 VTK、Boost、FLANN 的运行库目录加入 `PATH`；也可以使用 Qt Creator Kit 提供的运行环境。

```powershell
.\build-gui\Release\rgbd_match_gui.exe
```

NVIDIA GPU 版本可使用 CUDA Toolkit 编译。例如本机 RTX 3060 对应计算能力 8.6：

```powershell
cmake -S . -B build-gpu -G "Visual Studio 17 2022" -T "v142,cuda=12.8" -DCMAKE_CUDA_ARCHITECTURES=86 -DSURFACE_MATCH_CUDA=ON
cmake --build build-gpu --config Release --target rgbd_match_gui
```

如未安装 CUDA 工具链，可设置 `-DSURFACE_MATCH_CUDA=OFF` 构建 CPU 版本。GPU 不可用时，界面禁用 GPU 选项。

无需打开窗口的批量测试可运行 `rgbd_match_gui.exe --batch --output out/real_test`，并可用 `--intrinsics`、`--model`、`--rgb`、`--depth`、`--ratio-z`、`--z-min`、`--z-max`、`--voxel`、`--pixel-step`、`--max-distance`、`--iterations` 覆盖参数。使用 --algorithm ppf 选择新方案，使用 --algorithm fpfh 选择原方案；新方案可通过 --ppf-distance、--ppf-angle、--ppf-model-samples、--ppf-scene-samples、--ppf-candidates、--ppf-robust-scale 调整参数。`--ppf-gpu 1` 启用 CUDA，`--ppf-gpu 0` 选择 CPU；批量输出包含阶段耗时；初筛通过退出码为 `0`，低置信候选为 `3`，输入或写盘失败为 `2`。

### 运行命令行原型

```powershell
rgbd_surface_match.exe `
  --model-rgb model_rgb.png --model-depth model_depth.png --model-mask model_mask.png `
  --scene-rgb scene_rgb.png --scene-depth scene_depth.png `
  --fx 600 --fy 600 --cx 320 --cy 240 `
  --output pose.json --preview overlay.png
```

输出 `pose.json` 中的 `T_scene_from_model` 是 4×4 矩阵，平移单位为米。该变换把模板相机坐标中的点映射到场景相机坐标。若需要物体自身坐标系的位姿，还需指定模板拍摄时物体坐标系相对于模板相机的变换。

`overlay.png` 里绿色点表示变换后的模板深度与场景深度吻合；红色点表示不吻合。`depth_inlier_ratio` 是可见比较点中的匹配比例，`model_coverage` 是全部模板采样点中的匹配比例，`depth_rmse_m` 是吻合点的深度均方根误差。程序会写出弱匹配结果以便检查，同时以退出码 `3` 标记其不可靠；输入或算法错误使用退出码 `2`。

可用 `--depth-tolerance` 调整深度验收阈值（默认 0.02 米）、`--icp-distance` 调整 ICP 最大深度差（默认 0.05 米）、`--cloud-step` 调整模板点采样间隔（默认 3 像素）。应按相机噪声和物体尺寸调整这些值。

### 合成数据验证

`rgbd_synthetic_fixture` 会生成三块不同深度的带纹理模板及其平移后的场景。相机内参为 `fx=fy=600, cx=320, cy=240`；真实平移为 `(0.05, 0.025, 0)` 米。

```powershell
rgbd_synthetic_fixture.exe synthetic
rgbd_surface_match.exe `
  --model-rgb synthetic/model_rgb.png --model-depth synthetic/model_depth.png --model-mask synthetic/model_mask.png `
  --scene-rgb synthetic/scene_rgb.png --scene-depth synthetic/scene_depth.png --scene-mask synthetic/scene_mask.png `
  --fx 600 --fy 600 --cx 320 --cy 240 `
  --output synthetic/pose.json --preview synthetic/overlay.png
```

## 当前限制

几何 GUI 已支持 FPFH/RANSAC 与 PPF 全局搜索两种模式，输出得分最高的单个位姿。点云页使用 Qt 绘制正交投影；本机 PCL 附带的 VTK 缺少 Qt 集成模块，暂未使用 VTK 控件。真实应用前应收集多帧已知位姿样本，统计检出率与误差，并针对物体区域优化分割和全局匹配。

## 多目标并行与复测

PPF 投票、几何基元正反面、多视角模板和 CPU 候选精配准按阶段并行。默认每阶段最多使用 8 个工作线程，包含调用线程，实际数量受硬件、任务数和投票表内存限制。启动程序前可设置环境变量 `SURFACE_MATCH_THREADS` 为 1 至 16，设为 1 可串行复测这些阶段。此设置不限制 PCL、OpenCV 等库的内部线程。CUDA 精配准仍逐候选执行。

在项目根目录用 PowerShell 运行以下命令，可对比原生库单线程与八线程输出。先构建 C# Release 版本，确保依赖 DLL 位于构建目录。测试默认生成三个工件，每种算法预热一次并测量三次，按返回顺序保存位姿、覆盖率、命中数和 RMSE。命令会覆盖测试目录中同名前缀的记录。

```powershell
$fw = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
& "$fw\csc.exe" /nologo /codepage:65001 /platform:x64 /nowarn:0649 /r:System.Xaml.dll /r:$fw\WPF\PresentationCore.dll /r:$fw\WPF\WindowsBase.dll /out:build-csharp\Release\Check.exe csharp\SurfaceModel.cs csharp\WpfDemo\CloudIO.cs tests\ParallelMatchCheck.cs
if ($LASTEXITCODE) { throw "测试编译失败" }
$previous = $env:SURFACE_MATCH_THREADS
Push-Location build-csharp\Release
try {
    foreach ($n in 1,8) {
        $env:SURFACE_MATCH_THREADS = "$n"
        .\Check.exe "run$n-"
        if ($LASTEXITCODE) { throw "匹配测试失败" }
    }
    foreach ($k in 1..3) {
        $hashes = Get-FileHash "run[18]-$k-[0-3].bin"
        if ($hashes.Count -ne 8 -or ($hashes.Hash | Sort-Object -Unique | Measure-Object).Count -ne 1) {
            throw "算法 $k 的输出不一致"
        }
    }
} finally {
    Pop-Location
    $env:SURFACE_MATCH_THREADS = $previous
}
```

现场复测可在输出前缀后追加模板、场景两个 PLY 路径。测试固定使用场景 Z 范围 600 至 700 毫米、体素 6 毫米、模板采样 180、场景采样 1000、最大对应距离 15 毫米、覆盖率 0.6、最多 4 个目标。现场需另核实命中数量，空结果相同不能证明精度。
