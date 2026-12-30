using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
using SurfaceMatching;

namespace WpfDemo
{
    /// <summary>建模与查找工作台。界面线程拥有唯一的有效模型，串行启动工作任务，切换模板或关闭窗口时释放句柄。结果按场景帧整体替换。</summary>
    public partial class MainWindow : Window
    {
        private SurfaceModel model; // 当前模板的原生索引，由窗口负责释放。
        private float[] template, scene; // 当前显示的模板与场景，毫米坐标。
        private Match[] matches; // 与下拉列表索引一一对应的结果。
        private bool busy, closing; // 任务执行时延迟关闭，避免释放正在使用的模型。
        private long createMs; // 上一次成功建模耗时，不含文件读取。

        /// <summary>在界面线程初始化默认值，恢复软件目录中的参数并启动自动保存，记录启动日志，将视图拾取结果同步到底栏。窗口和视图一同释放，建模由用户触发。</summary>
        public MainWindow()
        {
            InitializeComponent();
            Algorithm.SelectedIndex = 0;
            Viewer.PickChanged += text => Coordinates.Text = text;
            Mode.SelectedIndex = 2;
            ScenePath.TextChanged += ClearScene;
            CameraPath.TextChanged += ClearScene;
            DepthPath.TextChanged += ClearScene;
            RgbPath.TextChanged += ClearScene;
            InitializeStorage();
        }

        /// <summary>选择合成模板及配套场景，恢复适合该曲面的体素、距离和最低得分。</summary>
        /// <param name="sender">内置示例按钮。</param>
        /// <param name="e">按钮路由事件，保留默认传播。</param>
        private void Sample(object sender, RoutedEventArgs e)
        {
            Mode.SelectedIndex = 2;
            Voxel.Text = "6"; Distance.Text = "10"; Threshold.Text = "0.8";
        }

        /// <summary>切换输入方式，仅在模板来源改变时失效模型，允许 PLY 与深度场景共用同一模板。</summary>
        /// <param name="sender">场景来源选择框。</param>
        /// <param name="e">包含切换前后选项的事件数据。</param>
        private void SwitchMode(object sender, SelectionChangedEventArgs e)
        {
            bool sample = Mode.SelectedIndex == 2;
            if (ModelPath.IsEnabled == sample) InvalidateModel(sender, e);
            else ClearScene(sender, e);
            ModelPath.IsEnabled = !sample;
            PlyPanel.Visibility = Mode.SelectedIndex == 0 ? Visibility.Visible : Visibility.Collapsed;
            DepthPanel.Visibility = Mode.SelectedIndex == 1 ? Visibility.Visible : Visibility.Collapsed;
            ZPanel.Visibility = sample ? Visibility.Collapsed : Visibility.Visible;
        }

        /// <summary>依据按钮标记选择文件。选择真实模板时退出内置模式，取消选择保留原路径。</summary>
        /// <param name="sender">Tag 为目标文本框名称的浏览按钮。</param>
        /// <param name="e">点击事件，未修改传播状态。</param>
        private void Browse(object sender, RoutedEventArgs e)
        {
            var field = (TextBox)FindName((string)((Button)sender).Tag);
            var dialog = new OpenFileDialog { Filter = field == CameraPath ? "内参|*.txt" :
                field == ModelPath || field == ScenePath ? "点云|*.ply" :
                field == DepthPath ? "深度图|*.tif;*.tiff;*.png" : "彩色图|*.bmp;*.jpg;*.jpeg;*.png;*.tif;*.tiff" };
            if (dialog.ShowDialog(this) != true) return;
            if (field == ModelPath && Mode.SelectedIndex == 2) Mode.SelectedIndex = 0;
            field.Text = dialog.FileName;
        }

        /// <summary>在界面线程切换粗定位方法，仅 PPF 开放点对采样输入。释放旧句柄并清空关联结果，后台任务运行时输入区禁用。</summary>
        /// <param name="sender">粗定位算法下拉框。</param>
        /// <param name="e">选择变化事件，传给模板失效处理。</param>
        private void SwitchAlgorithm(object sender, SelectionChangedEventArgs e)
        {
            ModelSamples.IsEnabled = SceneSamples.IsEnabled = Algorithm.SelectedIndex == 0;
            InvalidateModel(sender, e);
        }

        /// <summary>算法、模板路径、体素或模板采样上限变化后立即释放旧索引并清空依赖结果，防止使用旧参数查找。</summary>
        /// <param name="sender">触发变更的输入控件。</param>
        /// <param name="e">文本或选择变化事件。</param>
        private void InvalidateModel(object sender, RoutedEventArgs e)
        {
            if (Viewer == null) return; // XAML 加载初期默认文本也会触发事件。
            model?.Dispose();
            model = null; template = null;
            FindButton.IsEnabled = false;
            Timing.Text = "";
            ClearScene(sender, e);
        }

        /// <summary>清除当前帧及其图像、位姿和耗时显示，保留可复用的模板预览。</summary>
        /// <param name="sender">发生变化的路径控件或当前操作按钮。</param>
        /// <param name="e">触发清理的路由事件。</param>
        private void ClearScene(object sender, RoutedEventArgs e)
        {
            matches = null; scene = null;
            Results.Items.Clear();
            Rgb.Source = Depth.Source = null;
            Tabs.SelectedIndex = 0;
            RgbTab.IsEnabled = DepthTab.IsEnabled = false;
            Score.Text = "匹配得分    —"; Pose.Text = "—";
            Counts.Text = template == null ? "" : $"模板  {template.Length/3:N0} 点";
            Hint.Visibility = template == null ? Visibility.Visible : Visibility.Collapsed;
            Viewer.ShowCloud(null, template, null);
            Timing.Text = model == null ? "" : $"建模 {createMs} ms";
            Status.Text = model == null ? "请选择模板并创建模型" : "模型已就绪，可查找新场景";
        }

        /// <summary>使用固定小数点解析有限参数，错误时将焦点移到对应输入框。</summary>
        /// <param name="box">包含待解析文本的非空控件，须在界面线程读取。</param>
        /// <param name="name">用于提示的中文参数名称。</param>
        /// <param name="min">允许的最小值，含边界。</param>
        /// <param name="max">允许的最大值，含边界。</param>
        /// <returns>有效的双精度参数。</returns>
        /// <exception cref="ArgumentException">文本无效或超出范围。</exception>
        private static double Number(TextBox box, string name, double min, double max)
        {
            double value;
            if (double.TryParse(box.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) &&
                value >= min && value <= max) return value;
            box.Focus();
            throw new ArgumentException($"{name}应在 {min} 到 {max} 之间");
        }

        /// <summary>在界面线程快照路径和过滤参数，避免计算线程访问 WPF 控件。仅对场景应用已勾选的 X、Y 范围，内置场景同样支持裁剪。</summary>
        /// <param name="create">为真只读取模板参数，为假按场景来源读取相应路径和采样约束。</param>
        /// <returns>交给单个后台任务使用的独立输入对象。</returns>
        /// <exception cref="ArgumentException">缺少必需路径、坐标区间无效或步长非整数。</exception>
        private CloudIO Snapshot(bool create)
        {
            var io = new CloudIO { Sample = Mode.SelectedIndex == 2, Path = (create ? ModelPath : ScenePath).Text.Trim() };
            if (!create && ClipX.IsChecked == true)
            {
                io.MinX = Number(XMin, "最小 X", -100000, 100000);
                io.MaxX = Number(XMax, "最大 X", -100000, 100000);
                if (io.MinX >= io.MaxX) throw new ArgumentException("最大 X 必须大于最小 X");
            }
            if (!create && ClipY.IsChecked == true)
            {
                io.MinY = Number(YMin, "最小 Y", -100000, 100000);
                io.MaxY = Number(YMax, "最大 Y", -100000, 100000);
                if (io.MinY >= io.MaxY) throw new ArgumentException("最大 Y 必须大于最小 Y");
            }
            if (io.Sample) return io;
            bool depth = !create && Mode.SelectedIndex == 1;
            if (!depth && !File.Exists(io.Path)) throw new ArgumentException(create ? "请选择模板 PLY" : "请选择场景 PLY");
            if (depth || (!create && ClipZ.IsChecked == true))
            {
                io.Min = Number(ZMin, "最小 Z", -100000, 100000);
                io.Max = Number(ZMax, "最大 Z", -100000, 100000);
                if (io.Min >= io.Max) throw new ArgumentException("最大 Z 必须大于最小 Z");
            }
            if (depth)
            {
                io.CameraPath = CameraPath.Text.Trim(); io.DepthPath = DepthPath.Text.Trim(); io.RgbPath = RgbPath.Text.Trim();
                if (!File.Exists(io.CameraPath) || !File.Exists(io.DepthPath)) throw new ArgumentException("请选择相机内参和深度图");
                io.Ratio = Number(Ratio, "深度比例", .0001, 1000);
                double step = Number(Step, "采样步长", 1, 100);
                if (step != (int)step) throw new ArgumentException("采样步长必须为整数");
                io.Step = (int)step;
            }
            return io;
        }

        /// <summary>在界面线程检查采样或查找数量，拒绝小数和越界值，避免隐式取整改变用户设置。</summary>
        /// <param name="box">当前阶段的非空数量输入框。</param>
        /// <param name="name">错误提示使用的参数名称。</param>
        /// <param name="min">允许的最小数量，含边界。</param>
        /// <param name="max">允许的最大数量，含边界。</param>
        /// <returns>校验通过的整数上限。</returns>
        /// <exception cref="ArgumentException">输入不是范围内的整数，焦点返回输入框。</exception>
        private static int SampleLimit(TextBox box, string name, int min, int max)
        {
            int value;
            if (int.TryParse(box.Text, out value) && value >= min && value <= max) return value;
            box.Focus();
            throw new ArgumentException($"{name}须为 {min} 到 {max} 之间的整数");
        }

        /// <summary>串行调度读盘与 C# SDK 调用。建模绑定当前算法，仅 PPF 读取模板点数上限，查找读取场景采样及产品数量上限。场景先按范围裁剪并显示，少于一百点时跳过配准。执行前保存参数，界面线程提交结果并记录耗时和异常，失败时恢复输入，关闭请求延迟至后台退出。</summary>
        /// <param name="sender">创建或查找按钮，用于选择 SDK 入口。</param>
        /// <param name="e">点击事件，传给结果清理流程。</param>
        private async void Run(object sender, RoutedEventArgs e)
        {
            if (busy) return;
            bool create = sender == CreateButton;
            FlushSettings();
            string action = create ? "创建模型" : "查找模型";
            WriteLog(action + " 开始 " + SettingsJson());
            try
            {
                var input = Snapshot(create);
                float voxel = (float)Number(Voxel, "体素边长", .1, 1000);
                // 下拉顺序对应 SDK 从 1 开始的编号，在界面线程固定本次任务的选择。
                var method = (CoarseMethod)(Algorithm.SelectedIndex + 1);
                int samples = method != CoarseMethod.Ppf ? (create ? 450 : 2000)
                            : create ? SampleLimit(ModelSamples, "模板采样上限", 50, 3000)
                                     : SampleLimit(SceneSamples, "场景采样上限", 100, 10000);
                int numMatches = create ? 0 : SampleLimit(NumMatches, "最多查找数量", 1, 10);
                double minScore = create ? 0 : Number(Threshold, "最低得分", 0, 1);
                double distance = create ? 0 : Number(Distance, "对应距离", .1, 10000);
                if (create) InvalidateModel(sender,e); else ClearScene(sender,e);
                busy = Busy.IsIndeterminate = true;
                Busy.Visibility = Visibility.Visible;
                Inputs.IsEnabled = false;
                Status.Text = create ? "正在加载模板并创建模型…" : "正在读取场景并执行配准…";
                var timer = Stopwatch.StartNew();
                var points = await Task.Run(() => input.Load(!create));
                long readMs = timer.ElapsedMilliseconds;
                timer.Restart();
                if (create)
                {
                    model = await Task.Run(() => SurfaceModel.createModel(points, voxel, samples, method));
                    createMs = timer.ElapsedMilliseconds;
                    template = points;
                    ClearScene(sender,e);
                    Timing.Text = $"读取 {readMs} ms    建模 {createMs} ms";
                    FindButton.IsEnabled = true;
                    WriteLog("建模成功 " + Counts.Text + " " + Timing.Text);
                }
                else
                {
                    scene = points;
                    Rgb.Source = input.Rgb; Depth.Source = input.Depth;
                    RgbTab.IsEnabled = input.Rgb != null; DepthTab.IsEnabled = input.Depth != null;
                    Counts.Text = $"模板  {template.Length/3:N0} 点     过滤后场景  {scene.Length/3:N0} 点";
                    Viewer.ShowCloud(scene, null, null);
                    if (points.Length < 300)
                        throw new ArgumentException("过滤后场景不足 100 点，请检查坐标范围及采样步长");
                    matches = await Task.Run(() => model.findModel(points, minScore, distance, samples, numMatches));
                    Timing.Text = $"建模 {createMs} ms    读取 {readMs} ms    查找 {timer.ElapsedMilliseconds} ms";
                    for (int i=0; i<matches.Length; i++)
                        Results.Items.Add($"目标 {i+1}     {matches[i].Score:P2}     RMSE  {matches[i].Rmse:F3} mm");
                    if (matches.Length > 0) Results.SelectedIndex = 0;
                    Status.Text = matches.Length == 0 ? "未找到符合得分要求的目标" : $"查找完成，共 {matches.Length} 个目标";
                    WriteLog(Status.Text + " " + Counts.Text + " " + Timing.Text);
                    foreach (var item in Results.Items) WriteLog(item.ToString());
                }
            }
            catch (Exception ex)
            {
                WriteLog(action + "失败 " + ex);
                Status.Text = "操作失败  " + ex.GetBaseException().Message;
            }
            finally
            {
                busy = Busy.IsIndeterminate = false;
                Busy.Visibility = Visibility.Hidden;
                Inputs.IsEnabled = true;
                if (closing) Close();
            }
        }

        /// <summary>按已排序的结果索引同步更新分数、内点数、行优先矩阵和绿色模板，不重复执行配准。</summary>
        /// <param name="sender">匹配结果下拉框。</param>
        /// <param name="e">选择变化事件，列表清空时忽略。</param>
        private void SelectMatch(object sender, SelectionChangedEventArgs e)
        {
            int i = Results.SelectedIndex;
            if (i < 0 || matches == null) return;
            var hit = matches[i];
            Score.Text = $"匹配得分   {hit.Score:P2}     ·     {hit.Inliers:N0} 内点";
            var p = hit.Pose;
            var rows = new string[4];
            for (int j=0; j<16; j+=4)
                rows[j/4] = $"{p[j],10:F4}{p[j+1],10:F4}{p[j+2],10:F4}{p[j+3],11:F4}";
            Pose.Text = string.Join(Environment.NewLine,rows);
            Viewer.ShowCloud(scene,template,p);
        }

        /// <summary>恢复三维视图的初始观察方向与缩放，并切换回点云页。</summary>
        /// <param name="sender">重置视角按钮。</param>
        /// <param name="e">点击事件，保留默认传播。</param>
        private void Reset(object sender, RoutedEventArgs e)
        {
            Tabs.SelectedIndex = 0; Viewer.Reset();
        }

        /// <summary>将当前投影或图像以 PNG 写入用户选择的位置，编码后关闭文件并记录结果，失败时在状态栏提示。</summary>
        /// <param name="sender">保存按钮。</param>
        /// <param name="e">点击事件，不修改传播状态。</param>
        private void Save(object sender, RoutedEventArgs e)
        {
            var source = (Tabs.SelectedIndex == 0 ? Viewer.Source : Tabs.SelectedIndex == 1 ? Rgb.Source : Depth.Source) as BitmapSource;
            if (source == null || (template == null && Tabs.SelectedIndex == 0)) { Status.Text = "当前没有可保存的图像"; WriteLog(Status.Text); return; }
            var dialog = new SaveFileDialog { Filter = "PNG 图像|*.png", FileName = "view.png" };
            if (dialog.ShowDialog(this) != true) return;
            try
            {
                var encoder = new PngBitmapEncoder();
                encoder.Frames.Add(BitmapFrame.Create(source));
                using (var file = File.Create(dialog.FileName)) encoder.Save(file);
                Status.Text = "已保存  " + dialog.FileName; WriteLog(Status.Text);
            }
            catch (Exception ex) { Status.Text = "保存失败  " + ex.Message; WriteLog("保存失败 " + ex); }
        }

        /// <summary>计算中先取消本次关闭，任务结束后再保存待写参数、记录退出并释放模板，避免原生调用与释放竞争。</summary>
        /// <param name="e">窗口关闭事件，计算期间将 Cancel 设为真。</param>
        protected override void OnClosing(CancelEventArgs e)
        {
            base.OnClosing(e);
            if (busy)
            {
                closing = e.Cancel = true;
                Status.Text = "正在等待计算结束后关闭…";
            }
            else if (!e.Cancel)
            {
                FlushSettings();
                WriteLog("程序退出");
                model?.Dispose();
            }
        }
    }
}
