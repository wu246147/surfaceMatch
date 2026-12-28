using System;
using System.Collections.Generic;
using SurfaceMatching;

/// <summary>独立控制台示例，通过非对称曲面生成毫米点云，验证同一个模板的跨帧复用，无需相机或文件。</summary>
internal static class Program
{
    /// <summary>生成已知平移的两帧场景，输出最佳位姿和评分，离开作用域时释放模板。</summary>
    /// <returns>两次平移误差均小于一毫米返回零，未命中或位姿不符返回一，运行异常返回二。</returns>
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
