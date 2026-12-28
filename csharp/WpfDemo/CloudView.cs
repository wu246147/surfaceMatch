using System;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace WpfDemo
{
    /// <summary>界面线程专用的正交点云视图。保存抽样场景和已变换模板，绘制时同步记录可见像素对应的点。选中状态随换帧清空，不改变算法输入。</summary>
    public sealed class CloudView : Grid
    {
        private float[][] layers = new float[0][]; // 先绘制场景，再覆盖绿色模板。
        private readonly double[] center = new double[3]; // 当前两层共同包围盒中心，毫米。
        private double radius = 1, yaw, pitch, zoom, panX, panY; // 旋转以弧度计，平移以视图像素计。
        private Point last; // 捕获鼠标期间的上一帧位置。
        private readonly Image surface = new Image { Stretch = Stretch.Fill }; // 位图只承担显示，鼠标与尺寸由父网格接收。
        /// <summary>当前视图的只读访问入口，供界面线程导出 PNG，首次布局前可能为空。</summary>
        public BitmapSource Source => bitmap;
        private WriteableBitmap bitmap; // 界面线程独占的位图。
        private int[] pixels; // 每个像素一个 BGR32 整数。
        private int[] pointIds; // 零表示背景，正为场景、负为模板，绝对值减一是 XYZ 数组偏移。
        private int selected; // 选中的有符号点编号，旋转时随点重绘。
        private bool aligned, dragging; // 模板是否已变换到场景坐标系，以及本次按下是否已转为拖动。
        /// <summary>界面线程在单击或更换点云时通知底栏，文本包含点来源及毫米坐标或未命中提示。</summary>
        public event Action<string> PickChanged;

        /// <summary>绑定鼠标与尺寸事件。捕获鼠标后按系统拖动阈值区分单击与旋转，松开时归还捕获，右键平移及滚轮缩放不改变选点。</summary>
        public CloudView()
        {
            Background = Brushes.Transparent;
            Children.Add(surface);
            SizeChanged += (s,e) => Draw();
            MouseDown += (s,e) => { last = e.GetPosition(this); dragging = false; CaptureMouse(); };
            MouseUp += (s,e) =>
            {
                if (!IsMouseCaptured) return;
                ReleaseMouseCapture();
                if (!dragging && e.ChangedButton == System.Windows.Input.MouseButton.Left)
                    Pick(e.GetPosition(this));
            };
            MouseMove += (s,e) =>
            {
                if (!IsMouseCaptured) return;
                Point next = e.GetPosition(this);
                Vector delta = next - last;
                if (!dragging && Math.Abs(delta.X) < SystemParameters.MinimumHorizontalDragDistance &&
                    Math.Abs(delta.Y) < SystemParameters.MinimumVerticalDragDistance) return;
                dragging = true;
                if (e.LeftButton == System.Windows.Input.MouseButtonState.Pressed)
                { yaw += delta.X * .01; pitch += delta.Y * .01; }
                else { panX += delta.X; panY += delta.Y; }
                last = next;
                Draw();
            };
            MouseWheel += (s,e) => { zoom = Math.Max(.05, Math.Min(80, zoom * Math.Pow(1.2, e.Delta / 120.0))); Draw(); };
            Reset();
        }

        /// <summary>从最后一次绘制的像素索引中拾取最近的可见点。优先命中鼠标所在像素，空隙允许六个绘图像素的偏差。坐标直接取自点云，不反算屏幕深度。</summary>
        /// <param name="position">相对视图左上角的 WPF 逻辑坐标。越界或附近无点时取消选择并更新底栏。</param>
        private void Pick(Point position)
        {
            if (bitmap == null || ActualWidth < 4 || ActualHeight < 4) return;
            int w = bitmap.PixelWidth, h = bitmap.PixelHeight;
            int u = (int)Math.Floor(position.X * w / ActualWidth);
            int v = (int)Math.Floor(position.Y * h / ActualHeight);
            selected = 0;
            const int tolerance = 6;
            int best = tolerance * tolerance + 1;
            if (u >= 0 && v >= 0 && u < w && v < h)
            {
                for (int y = Math.Max(0,v-tolerance); y <= Math.Min(h-1,v+tolerance); y++)
                    for (int x = Math.Max(0,u-tolerance); x <= Math.Min(w-1,u+tolerance); x++)
                    {
                        int id = pointIds[y*w+x];
                        int distance = (x-u)*(x-u) + (y-v)*(y-v);
                        if (id == 0 || distance >= best) continue;
                        best = distance;
                        selected = id;
                    }
            }
            if (selected == 0) PickChanged?.Invoke("附近没有点，请单击红色或绿色点云");
            else
            {
                int i = Math.Abs(selected)-1;
                float[] p = layers[selected > 0 ? 0 : 1];
                string name = selected > 0 ? "场景" : aligned ? "配准模板（场景坐标）" : "模板（本地坐标）";
                PickChanged?.Invoke($"{name}    X = {p[i]:F3}    Y = {p[i+1]:F3}    Z = {p[i+2]:F3}    mm");
            }
            Draw();
        }

        /// <summary>更换点云、清空拾取状态并按合并包围盒居中。各层最多显示约十二万点，行优先模板矩阵左乘齐次列向量。</summary>
        /// <param name="scene">毫米场景 XYZ 数组，可空，长度为三的倍数。</param>
        /// <param name="model">毫米模板 XYZ 数组，可空，长度为三的倍数。</param>
        /// <param name="pose">模板到场景的16元素行优先矩阵，空时显示原始模板。</param>
        public void ShowCloud(float[] scene, float[] model, double[] pose)
        {
            selected = 0;
            aligned = pose != null;
            PickChanged?.Invoke("单击点云查看 XYZ 坐标（mm）");
            var min = new double[] { double.MaxValue, double.MaxValue, double.MaxValue };
            var max = new double[] { double.MinValue, double.MinValue, double.MinValue };
            layers = new float[2][];
            for (int layer = 0; layer < 2; layer++)
            {
                float[] src = (layer == 0 ? scene : model) ?? new float[0];
                int stride = 3 * Math.Max(1, (src.Length + 359999) / 360000);
                var dst = layers[layer] = new float[3 * ((src.Length + stride - 1) / stride)];
                int n = 0;
                for (int i = 0; i < src.Length; i += stride)
                    for (int j = 0; j < 3; j++)
                    {
                        int k = j * 4;
                        float v = layer == 0 || pose == null ? src[i+j] :
                            (float)(pose[k]*src[i] + pose[k+1]*src[i+1] + pose[k+2]*src[i+2] + pose[k+3]);
                        min[j] = Math.Min(v, min[j]); max[j] = Math.Max(v, max[j]);
                        dst[n++] = v;
                    }
            }
            radius = 1;
            for (int j = 0; j < 3; j++)
            {
                center[j] = (min[j] + max[j]) / 2;
                radius = Math.Max(radius, (max[j] - min[j]) / 2);
            }
            Reset();
        }

        /// <summary>恢复初始斜视角、居中位置和自适应倍率，在界面线程立即刷新当前点云。</summary>
        public void Reset()
        {
            yaw = -.35; pitch = -.44; zoom = 1; panX = panY = 0;
            Draw();
        }

        /// <summary>按 Y 轴和 X 轴依次旋转并正交投影，按实际覆盖顺序写入颜色与拾取编号。黄色标记仅修改显示，尺寸改变时才重新分配缓存。</summary>
        private void Draw()
        {
            int w = (int)ActualWidth, h = (int)ActualHeight;
            if (w < 4 || h < 4) return;
            if (bitmap == null || w != bitmap.PixelWidth || h != bitmap.PixelHeight)
            {
                bitmap = new WriteableBitmap(w,h,96,96,PixelFormats.Bgr32,null);
                pixels = new int[w*h];
                pointIds = new int[w*h];
                surface.Source = bitmap;
            }
            for (int i = 0; i < pixels.Length; i++) pixels[i] = 0x141922;
            Array.Clear(pointIds, 0, pointIds.Length);
            int markX = -1, markY = -1;
            double a = Math.Cos(yaw), b = Math.Sin(yaw), c = Math.Cos(pitch), d = Math.Sin(pitch);
            double scale = Math.Min(w,h) * .42 * zoom / radius;
            for (int l = 0; l < layers.Length; l++)
            {
                float[] p = layers[l];
                for (int i = 0; i < p.Length; i += 3)
                {
                    double x = p[i]-center[0], y = p[i+1]-center[1], z = p[i+2]-center[2];
                    int u = (int)(w*.5 + panX + scale*(a*x+b*z));
                    int v = (int)(h*.5 + panY - scale*(c*y-d*(-b*x+a*z)));
                    if (u < 0 || v < 0 || u >= w-2 || v >= h-2) continue;
                    int k = v*w+u;
                    int id = l == 0 ? i+1 : -(i+1);
                    pointIds[k] = pointIds[k+1] = pointIds[k+w] = pointIds[k+w+1] = id;
                    if (id == selected) { markX = u; markY = v; }
                    pixels[k] = pixels[k+1] = pixels[k+w] = pixels[k+w+1] = l == 0 ? 0xEC514D : 0x53EB90;
                }
            }
            // 用空心圆标识选点并保留中心的原始图层颜色。
            if (markX >= 0)
                for (int y = Math.Max(0,markY-7); y <= Math.Min(h-1,markY+7); y++)
                    for (int x = Math.Max(0,markX-7); x <= Math.Min(w-1,markX+7); x++)
                    {
                        int r2 = (x-markX)*(x-markX)+(y-markY)*(y-markY);
                        if (r2 >= 25 && r2 <= 49) pixels[y*w+x] = 0xFFDA58;
                    }
            bitmap.WritePixels(new Int32Rect(0,0,w,h), pixels, w*4, 0);
        }
    }
}
