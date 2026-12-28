using System;
using System.IO;
using System.Text;
using System.Globalization;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace WpfDemo
{
    /// <summary>单帧输入快照。界面线程读取参数，工作线程独占加载数据，完成后仅向界面交付冻结图像和毫米坐标，不持有文件句柄。</summary>
    internal sealed class CloudIO
    {
        internal string Path; // 模板或场景 PLY，内置示例不使用。
        internal string CameraPath; // 非空引用时启用深度反投影。
        internal string RgbPath; // 可选的彩色图路径。
        internal string DepthPath; // 单通道16位深度图。
        internal double Min = double.NegativeInfinity; // 场景 Z 下限，毫米。
        internal double Max = double.PositiveInfinity; // 场景 Z 上限，毫米。
        internal double MinX = double.NegativeInfinity; // 场景 X 下限，毫米，默认不限。
        internal double MaxX = double.PositiveInfinity; // 场景 X 上限，毫米，默认不限。
        internal double MinY = double.NegativeInfinity; // 场景 Y 下限，毫米，默认不限。
        internal double MaxY = double.PositiveInfinity; // 场景 Y 上限，毫米，默认不限。
        internal double Ratio; // 每个深度单位对应的毫米数。
        internal int Step; // 像素采样间隔，至少为一。
        internal bool Sample; // 使用内置曲面，无需文件。
        internal BitmapSource Rgb; // 冻结后的原始彩色图。
        internal BitmapSource Depth; // 按有效 Z 范围映射的灰度预览。
        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        /// <summary>判断点是否位于两个轴的闭区间内。使用场景毫米坐标，关闭的轴由无穷边界放行。</summary>
        /// <param name="x">点的横向坐标，单位毫米。</param>
        /// <param name="y">点的纵向坐标，单位毫米。</param>
        /// <returns>两个坐标均在各自范围内时返回真，任一越界或为 NaN 时返回假。</returns>
        private bool InRange(double x, double y)
        {
            return x >= MinX && x <= MaxX && y >= MinY && y <= MaxY;
        }

        /// <summary>按来源生成独立的 XYZ 数组。合成场景先平移再按场景 X、Y 范围筛选，模板使用未裁剪的数据。</summary>
        /// <param name="scene">为真表示读取场景，在内置模式下增加 (24,-12,18) 毫米平移。</param>
        /// <returns>交错排列的有限毫米坐标，点数要求交由算法检查。</returns>
        /// <exception cref="IOException">文件无法读取或中途结束。</exception>
        /// <exception cref="InvalidDataException">图像、内参或点云格式不支持。</exception>
        internal float[] Load(bool scene)
        {
            if (!Sample) return CameraPath == null ? ReadPly() : Project();
            var data = new List<float>();
            for (int x = 0; x <= 150; x += 2)
                for (int y = 0; y <= 96; y += 2)
                {
                    if (x > 90 && y > 60) continue;
                    if (scene && !InRange(x + 24, y - 12)) continue;
                    data.Add(x + (scene ? 24 : 0));
                    data.Add(y - (scene ? 12 : 0));
                    data.Add((float)(500 + 20 * Math.Sin(x / 22.0) + 12 * Math.Cos(y / 13.0) + x * y / 300.0) + (scene ? 18 : 0));
                }
            return data.ToArray();
        }

        /// <summary>逐字节读头，避免文本读取器预取二进制载荷。根据属性名取坐标，跳过强度、颜色等标量及顶点后的面数据。</summary>
        /// <returns>经过有限性与 XYZ 范围筛选的连续毫米坐标，文件在返回前关闭。</returns>
        /// <exception cref="InvalidDataException">头部过大、顶点布局无效或格式不支持。</exception>
        /// <exception cref="EndOfStreamException">点记录不完整。</exception>
        /// <exception cref="FormatException">文本数值无效。</exception>
        private float[] ReadPly()
        {
            using (var r = new BinaryReader(File.OpenRead(Path)))
            {
                var fields = new List<string>();
                var types = new List<string>();
                string format = "";
                int count = -1;
                bool vertex = false;
                while (true)
                {
                    var line = new StringBuilder();
                    byte b;
                    while ((b = r.ReadByte()) != 10)
                    {
                        if (r.BaseStream.Position > 1048576) throw new InvalidDataException("PLY 文件头过长");
                        line.Append((char)b);
                    }
                    string[] p = line.ToString().Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                    if (p.Length == 0) continue;
                    if (p[0] == "end_header") break;
                    if (p[0] == "format" && p.Length >= 2) format = p[1];
                    if (p[0] == "element" && p.Length == 3)
                    {
                        vertex = p[1] == "vertex";
                        if (vertex) count = int.Parse(p[2], Inv);
                        else if (count < 0 && p[2] != "0") throw new InvalidDataException("顶点须为首个非空元素");
                    }
                    if (vertex && p[0] == "property")
                    {
                        if (p.Length != 3) throw new InvalidDataException("不支持列表型顶点属性");
                        fields.Add(p[2]);
                        types.Add(p[1]);
                    }
                }
                int ix = fields.IndexOf("x"), iy = fields.IndexOf("y"), iz = fields.IndexOf("z");
                bool ascii = format == "ascii";
                if ((!ascii && format != "binary_little_endian") || count <= 0 || Math.Min(ix, Math.Min(iy, iz)) < 0)
                    throw new InvalidDataException("请选择含 x、y、z 的 ASCII 或小端二进制 PLY");
                var values = new float[fields.Count];
                var data = new List<float>(3 * Math.Min(count, 4000000));
                using (var reader = new StreamReader(r.BaseStream, Encoding.ASCII, false, 65536, true))
                for (int n = 0; n < count; n++)
                {
                    if (ascii)
                    {
                        string row = reader.ReadLine();
                        if (row == null) throw new EndOfStreamException("PLY 顶点数量不足");
                        string[] p = row.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                        if (p.Length < fields.Count) throw new InvalidDataException("PLY 顶点属性缺失");
                        values[ix] = Parse(p[ix]); values[iy] = Parse(p[iy]); values[iz] = Parse(p[iz]);
                    }
                    else
                    {
                        for (int j = 0; j < types.Count; j++)
                            switch (types[j])
                            {
                                case "float": case "float32": values[j] = r.ReadSingle(); break;
                                case "double": case "float64": values[j] = (float)r.ReadDouble(); break;
                                case "char": case "int8": values[j] = r.ReadSByte(); break;
                                case "uchar": case "uint8": values[j] = r.ReadByte(); break;
                                case "short": case "int16": values[j] = r.ReadInt16(); break;
                                case "ushort": case "uint16": values[j] = r.ReadUInt16(); break;
                                case "int": case "int32": values[j] = r.ReadInt32(); break;
                                case "uint": case "uint32": values[j] = r.ReadUInt32(); break;
                                default: throw new InvalidDataException("不支持的顶点类型 " + types[j]);
                            }
                    }
                    float x = values[ix], y = values[iy], z = values[iz];
                    if (!(Math.Abs(x) <= float.MaxValue && Math.Abs(y) <= float.MaxValue &&
                          Math.Abs(z) <= float.MaxValue && z >= Min && z <= Max && InRange(x,y))) continue;
                    data.Add(x); data.Add(y); data.Add(z);
                }
                return data.ToArray();
            }
        }

        /// <summary>按小数点格式解析坐标，兼容 PCL 输出的小写 nan，交由上层统一过滤。</summary>
        /// <param name="s">单个非空 ASCII 坐标字段。</param>
        /// <returns>毫米坐标或无效深度对应的 NaN。</returns>
        /// <exception cref="FormatException">无法识别的数值。</exception>
        private static float Parse(string s)
        {
            return s.Equals("nan", StringComparison.OrdinalIgnoreCase) ? float.NaN : float.Parse(s, NumberStyles.Float, Inv);
        }

        /// <summary>在工作线程完整解码首帧并冻结，使 UI 可跨线程读取且源文件可立即关闭。</summary>
        /// <param name="path">存在且可读的图像文件路径。</param>
        /// <returns>保留原始像素格式的只读图像。</returns>
        /// <exception cref="NotSupportedException">图像缺少对应解码器。</exception>
        private static BitmapSource Image(string path)
        {
            using (var stream = File.OpenRead(path))
            {
                var image = BitmapDecoder.Create(stream, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad).Frames[0];
                image.Freeze();
                return image;
            }
        }

        /// <summary>读取 Qt 示例使用的 fx、fy、cx、cy 赋值文本，将非零深度乘比例得到毫米值，再按针孔模型反投影。彩色图仅供预览。</summary>
        /// <returns>按像素步长和 XYZ 区间筛选的场景数组。深度预览保留整个有效 Z 范围，方便对照裁剪前的画面。</returns>
        /// <exception cref="InvalidDataException">焦距、内参或深度像素格式无效。</exception>
        /// <exception cref="IOException">无法读取图像或内参文件。</exception>
        private float[] Project()
        {
            var k = new Dictionary<string, double>();
            foreach (Match m in Regex.Matches(File.ReadAllText(CameraPath), @"\b(fx|fy|cx|cy)\s*[:=]\s*([-+0-9.eE]+)"))
                k[m.Groups[1].Value] = double.Parse(m.Groups[2].Value, Inv);
            if (k.Count != 4 || k["fx"] <= 0 || k["fy"] <= 0) throw new InvalidDataException("内参需要 fx、fy、cx、cy，焦距须为正");
            var raw = Image(DepthPath);
            if (raw.Format != PixelFormats.Gray16) throw new InvalidDataException("请选择 16 位单通道深度图");
            if (!string.IsNullOrWhiteSpace(RgbPath)) Rgb = Image(RgbPath);
            int w = raw.PixelWidth, h = raw.PixelHeight;
            var pixels = new ushort[checked(w * h)];
            raw.CopyPixels(pixels, w * 2, 0);
            var gray = new byte[pixels.Length];
            var data = new List<float>();
            double fx = k["fx"], fy = k["fy"], cx = k["cx"], cy = k["cy"];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = y * w + x;
                    double z = pixels[i] * Ratio;
                    if (z <= 0 || z < Min || z > Max) continue;
                    gray[i] = (byte)(255 * (z - Min) / (Max - Min));
                    if (x % Step != 0 || y % Step != 0) continue;
                    // X、Y 边界使用毫米，不可直接比较像素下标。
                    float px = (float)((x - cx) * z / fx);
                    float py = (float)((y - cy) * z / fy);
                    if (!InRange(px, py)) continue;
                    data.Add(px);
                    data.Add(py);
                    data.Add((float)z);
                }
            Depth = BitmapSource.Create(w, h, 96, 96, PixelFormats.Gray8, null, gray, w);
            Depth.Freeze();
            return data.ToArray();
        }
    }
}
