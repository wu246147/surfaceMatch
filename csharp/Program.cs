using System;
using System.Collections.Generic;
using SurfaceMatching;

/// <summary>独立控制台示例，通过非对称曲面生成毫米点云，验证同一个模板的跨帧复用，无需相机或文件。</summary>
internal static class Program
{
    /// <summary>生成已知平移的两帧场景，输出最佳位姿和评分，再检查旋转多件场景的数量和位姿，离开作用域时释放模板。</summary>
    /// <returns>单件及多件校验均通过返回零，未命中或位姿不符返回一，运行异常返回二。</returns>
    private static int Main()
    {
        try
        {
            var points = new List<float>();
            for (int x = 0; x <= 150; x += 2)
                for (int y = 0; y <= 96; y += 2)
                {
                    if (x > 90 && y > 60) continue;
                    points.Add(x);
                    points.Add(y);
                    points.Add((float)(500 + 20 * Math.Sin(x / 22.0) + 12 * Math.Cos(y / 13.0) + x * y / 300.0));
                }
            float[] template = points.ToArray();
            using (var model = SurfaceModel.createModel(template, voxel: 6))
            {
                foreach (int dx in new[] { 24, 48 })
                {
                    // 实际应用中将这一段替换为相机输出的有效 XYZ 毫米坐标。
                    float[] scene = (float[])template.Clone();
                    for (int i = 0; i < scene.Length; i += 3)
                    {
                        scene[i] += dx;
                        scene[i + 1] -= 12;
                        scene[i + 2] += 18;
                    }
                    Match[] matches = model.findModel(scene, minScore: 0.8, distance: 10);
                    if (matches.Length == 0)
                    {
                        Console.Error.WriteLine("未找到目标");
                        return 1;
                    }
                    Match best = matches[0];
                    Console.WriteLine("覆盖率 {0:P2}，内点 {1}，RMSE {2:F4} mm", best.Score, best.Inliers, best.Rmse);
                    double[] p = best.Pose;
                    for (int i = 0; i < 16; i += 4)
                        Console.WriteLine("{0,10:F4} {1,10:F4} {2,10:F4} {3,10:F4}", p[i], p[i+1], p[i+2], p[i+3]);
                    if (Math.Sqrt(Math.Pow(p[3]-dx, 2) + Math.Pow(p[7]+12, 2) + Math.Pow(p[11]-18, 2)) >= 1)
                        return 1;
                }
                // 六个已知位置，奇数工件绕 Z 轴转 180 度，再平移到同一网格内。
                var multi = new float[template.Length * 6];
                for (int k = 0; k < 6; ++k)
                {
                    bool flip = k % 2 != 0;
                    for (int i = 0; i < template.Length; i += 3)
                    {
                        int j = k * template.Length + i;
                        multi[j] = (flip ? 150 - template[i] : template[i]) + 210 * (k % 3);
                        multi[j+1] = (flip ? 96 - template[i+1] : template[i+1]) + 160 * (k / 3);
                        multi[j+2] = template[i+2] + 3 * k;
                    }
                }
                foreach (int limit in new[] { 1, 5, 10 })
                {
                    var found = model.findModel(multi, 0.8, 10, 2000, limit);
                    Console.WriteLine("最多查找 {0} 件，实际找到 {1} 件", limit, found.Length);
                    if (found.Length != Math.Min(limit, 6)) return 1;
                    var seen = new HashSet<int>();
                    foreach (var hit in found)
                    {
                        var p = hit.Pose;
                        // Z 平移相隔 3 毫米，可独立标识各件，检查重复结果和错误方向。
                        int k = (int)Math.Round(p[11] / 3);
                        bool flip = k % 2 != 0;
                        if (k < 0 || k >= 6 || !seen.Add(k) || Math.Abs(p[11] - 3*k) >= 1 ||
                            Math.Abs(p[0] - (flip ? -1 : 1)) > 0.01 ||
                            Math.Abs(p[3] - 210*(k%3) - (flip ? 150 : 0)) >= 1 ||
                            Math.Abs(p[7] - 160*(k/3) - (flip ? 96 : 0)) >= 1) return 1;
                    }
                }
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex);
            return 2;
        }
    }
}
