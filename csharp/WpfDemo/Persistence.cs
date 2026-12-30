using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;

namespace WpfDemo
{
    /// <summary>主窗口的本地存储部分。仅在界面线程操作输入控件和文件，后台配准不持有文件句柄。
    /// 参数按控件名称映射，恢复完成后才订阅变化事件，避免默认值覆盖上次输入。</summary>
    public partial class MainWindow
    {
        // 使用程序基目录，避免文件对话框或快捷方式改变工作目录后写错位置。
        private readonly string configPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "config.json");
        private readonly DispatcherTimer saveTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(400) };
        private TextBox[] fields; // 仅包含参数和文件路径，排除位姿等结果控件。
        private CheckBox[] filters; // 三个坐标轴的裁剪开关。
        private ComboBox[] choices; // 数据来源与算法，按原有零基下标保存。
        private bool dirty; // 保存失败后保留待写状态，操作或关闭时重试。
        private bool backupNeeded; // 损坏配置首次替换时保留原文件。
        private string configError, logError; // 两类故障分别保留，避免成功写日志掩盖配置错误。

        /// <summary>在窗口控件及默认值就绪后调用一次。恢复已知字段，缺失字段保留默认值；
        /// 首次启动创建配置，解析失败保留原件，读取权限异常时禁止本次会话覆盖原文件。</summary>
        private void InitializeStorage()
        {
            fields = new[] { ModelPath, ScenePath, CameraPath, RgbPath, DepthPath, Ratio, Step,
                XMin, XMax, YMin, YMax, ZMin, ZMax, Voxel, Distance, Threshold, NumMatches, ModelSamples, SceneSamples };
            filters = new[] { ClipX, ClipY, ClipZ };
            choices = new[] { Mode, Algorithm };
            WriteLog("程序启动");
            try
            {
                var data = new JavaScriptSerializer().DeserializeObject(File.ReadAllText(configPath, Encoding.UTF8))
                    as Dictionary<string, object>;
                if (data == null) throw new FormatException("配置根节点必须为对象");
                object value;
                foreach (var field in fields)
                    if (data.TryGetValue(field.Name, out value) && value is string) field.Text = (string)value;
                foreach (var filter in filters)
                    if (data.TryGetValue(filter.Name, out value) && value is bool) filter.IsChecked = (bool)value;
                foreach (var choice in choices)
                    if (data.TryGetValue(choice.Name, out value) && value is int &&
                        (int)value >= 0 && (int)value < choice.Items.Count) choice.SelectedIndex = (int)value;
                WriteLog("已恢复配置");
            }
            catch (FileNotFoundException)
            {
                dirty = true;
                FlushSettings();
            }
            catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException || ex is FormatException)
            {
                backupNeeded = true;
                configError = "配置格式错误，使用默认值，下次保存时备份原文件。" + ex.Message;
                WriteLog("配置解析失败 " + ex);
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
            {
                configError = "配置读取失败，本次暂停自动保存。" + ex.Message;
                WriteLog("配置读取失败 " + ex);
                return;
            }
            saveTimer.Tick += SavePending;
            foreach (var field in fields) field.TextChanged += ScheduleSave;
            foreach (var filter in filters)
            {
                filter.Checked += ScheduleSave;
                filter.Unchecked += ScheduleSave;
            }
            foreach (var choice in choices) choice.SelectionChanged += ScheduleSave;
        }

        /// <summary>在界面线程标记待写状态并重新计时，合并连续键入或示例按钮引起的多项更新。</summary>
        /// <param name="sender">已订阅的参数输入控件。</param>
        /// <param name="e">文本、勾选或选择变化事件，不阻止原有界面逻辑。</param>
        private void ScheduleSave(object sender, RoutedEventArgs e)
        {
            dirty = true;
            saveTimer.Stop();
            saveTimer.Start();
        }

        /// <summary>在最后一次编辑后由界面计时器触发，交给统一保存入口停表并提交快照。</summary>
        /// <param name="sender">窗口持有的延时保存计时器。</param>
        /// <param name="e">计时器事件，不包含参数数据。</param>
        private void SavePending(object sender, EventArgs e)
        {
            FlushSettings();
        }

        /// <summary>从界面读取所有参数。原样保存文本以保留小数格式，数值范围仍在执行操作时校验。</summary>
        /// <returns>包含文本、布尔开关和零基选择下标的 JSON 对象字符串。</returns>
        private string SettingsJson()
        {
            var data = new Dictionary<string, object>();
            foreach (var field in fields) data[field.Name] = field.Text;
            foreach (var filter in filters) data[filter.Name] = filter.IsChecked == true;
            foreach (var choice in choices) data[choice.Name] = choice.SelectedIndex;
            return new JavaScriptSerializer { MaxJsonLength = int.MaxValue }.Serialize(data);
        }

        /// <summary>界面线程停止计时并保存待写参数。先写同目录唯一临时文件，再原子替换；
        /// 写入失败保留待写标记并提示，清理失败记录到日志，不影响模型生命周期。</summary>
        private void FlushSettings()
        {
            saveTimer.Stop();
            if (!dirty) return;
            string temp = configPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                File.WriteAllText(temp, SettingsJson(), new UTF8Encoding(false));
                if (File.Exists(configPath))
                    File.Replace(temp, configPath, backupNeeded ? configPath + "." + Guid.NewGuid().ToString("N") + ".bak" : null, true);
                else File.Move(temp, configPath);
                dirty = backupNeeded = false;
                configError = null;
                WriteLog("已保存配置");
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
            {
                configError = "配置保存失败 " + ex.Message;
                WriteLog("配置保存失败 " + ex);
                try { File.Delete(temp); }
                catch (Exception cleanup) when (cleanup is IOException || cleanup is UnauthorizedAccessException || cleanup is System.Security.SecurityException)
                {
                    WriteLog("配置临时文件清理失败 " + cleanup);
                }
            }
        }

        /// <summary>在界面线程按本地日期追加 UTF-8 日志，每次重新确定日期并关闭文件，跨午夜自动切换。
        /// 写入失败在独立提示栏报告，避免递归记录错误或覆盖配准状态。</summary>
        /// <param name="message">本次操作的非空说明，可包含参数、耗时、目标信息或完整异常堆栈。</param>
        private void WriteLog(string message)
        {
            try
            {
                var now = DateTime.Now;
                var directory = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "log");
                Directory.CreateDirectory(directory);
                string path = Path.Combine(directory, now.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) + ".txt");
                File.AppendAllText(path, now.ToString("HH:mm:ss.fff", CultureInfo.InvariantCulture) + "  " +
                    message + Environment.NewLine, new UTF8Encoding(false));
                logError = null;
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is System.Security.SecurityException)
            {
                logError = "日志写入失败 " + ex.Message;
                System.Diagnostics.Trace.TraceError("{0} {1}", message, ex);
            }
            StorageWarning.Text = ((configError ?? "") + " " + logError).Trim();
            StorageWarning.Visibility = StorageWarning.Text.Length == 0 ? Visibility.Collapsed : Visibility.Visible;
        }
    }
}
