# SurfaceMatching 点云匹配包

旧版调用默认使用 PPF。新重载 `SurfaceModel.createModel(xyz, voxel, 450, CoarseMethod.MultiView)` 支持 Ppf、MultiView 和 Primitive。算法在创建模型时确定，切换前请释放旧模型。请配套更新托管库、原生库及随包提供的 OpenCV 运行库。

在 Windows x64、.NET Framework 4.8、已安装 VC++ x64 运行库的环境下，从控制台运行 Demo.exe。示例使用合成点云，不会连接相机或机器人。

项目平台选 x64，引用 SurfaceMatching.dll，把包内全部 DLL 放到应用 EXE 同目录。Program.cs 为调用示例。若改为直接引入 SurfaceModel.cs，请勿同时引用同名托管库。

```csharp
using SurfaceMatching;
// templateXyz 和 sceneXyz 均为 float[]，依次存放 x0,y0,z0,x1,y1,z1,...，单位毫米。
using (var model = SurfaceModel.createModel(templateXyz, voxel: 6))
{
    // 多帧处理时只需循环下面的查找步骤。
    Match[] hits = model.findModel(sceneXyz, minScore: 0.6, distance: 35);
    if (hits.Length > 0)
        Console.WriteLine("平移(mm) {0}, {1}, {2}", hits[0].Pose[3], hits[0].Pose[7], hits[0].Pose[11]);
}
```

- 去掉无效深度、NaN 和无穷坐标。粗细采样后分别至少保留 20 和 100 点，且须有足够有效法向和点对。体素与距离应按工件尺寸和噪声调整。
- 旧接口最多返回 4 件。调用 model.findModel(xyz, 0.6, 10, 2000, 5) 可指定最多返回 5 件（范围 1–10）。空间分组后轮流精配准，预算为请求数的 3 倍，最少 4 个。Score 为精模板的命中比例，Inliers 为命中点数，Rmse 为命中距离均方根（毫米）。distance 同时影响配准与覆盖率。无合格目标返回空数组，原生输入或配准错误抛出 InvalidOperationException。
- Pose 按行保存 4×4 模板到场景变换，场景点 = R × 模板点 + t（列向量）。输出仍在场景坐标系内，未做手眼转换。
- 在源码仓库运行 csharp\build.cmd 可重建、执行示例并在 out 生成压缩包。沿用项目 CMake、Qt、OpenCV、PCL 1.12.1 及 VS2022 v142 工具链，可通过 PCL_ROOT 指定 PCL 安装目录。运行示例无需安装 Qt 或 CUDA。

## PPF 采样参数

可使用 SurfaceModel.createModel(templateXyz, voxel: 6, modelSamples: 450) 和 model.findModel(sceneXyz, minScore: 0.6, distance: 35, sceneSamples: 2000)。模板上限为 50–3000，场景上限为 100–10000，单位为点。旧调用仍使用默认值 450 和 2000。升级时请同时替换 SurfaceMatching.dll 与 SurfaceMatchNative.dll。
