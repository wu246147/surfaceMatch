using System;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace SurfaceMatching
{
    /// <summary>单个目标的独立结果快照。矩阵由本对象持有，修改数组不会影响原生模型或其他结果，跨线程共享时请保持只读。</summary>
    public sealed class Match
    {
        /// <summary>模板到场景的行优先齐次矩阵，左乘列向量，索引3、7、11为毫米平移。</summary>
        public readonly double[] Pose = new double[16];
        /// <summary>精模板点中命中场景的比例，范围为零到一。</summary>
        public readonly double Score;
        /// <summary>距离不超过匹配上限的精模板点数。</summary>
        public readonly int Inliers;
        /// <summary>命中点三维距离的均方根，单位毫米。</summary>
        public readonly double Rmse;

        /// <summary>按原生布局复制一个目标，使结果在模型释放后仍可读取。</summary>
        /// <param name="data">非空原生输出数组，每条记录占19个双精度数。</param>
        /// <param name="offset">当前记录起点，从零开始，后方至少剩19个元素。</param>
        internal Match(double[] data, int offset)
        {
            Array.Copy(data, offset, Pose, 0, 16);
            Score = data[offset + 16];
            Inliers = (int)data[offset + 17];
            Rmse = data[offset + 18];
        }
    }

    /// <summary>指定建模和后续查找共用的粗定位方法。编号与原生接口一致，零无效，不支持组合；切换时须新建模型。</summary>
    public enum CoarseMethod
    {
        /// <summary>默认算法，按点对特征投票生成位姿。</summary>
        Ppf = 1,
        /// <summary>按多方向正交投影匹配轮廓并估计深度。</summary>
        MultiView = 2,
        /// <summary>匹配主平面上的孔对或外框，要求存在稳定平面。</summary>
        Primitive = 3
    }

    /// <summary>持有一个只读模板索引，通过 createModel 创建后可对多帧调用 findModel。使用 using 确保释放，禁止手动释放底层指针。</summary>
    /// <remarks>仅用于 x64。每次查找独占输出区，P/Invoke 在调用期间保持句柄有效。输入数组在调用完成前不得修改。</remarks>
    public sealed class SurfaceModel : SafeHandleZeroOrMinusOneIsInvalid
    {
        private const string Library = "SurfaceMatchNative.dll";
        private const int Capacity = 4; // 旧接口默认最多返回四个结果。
        private const int Stride = 19; // 矩阵16项和三项评分数据。

        /// <summary>供封送器创建空句柄，成功接收原生返回值后由 SafeHandle 接管释放责任。</summary>
        private SurfaceModel() : base(true) {}

        /// <summary>同步传入模板，原生端复制坐标并缓存体素点云和特征。</summary>
        /// <param name="xyz">只读毫米 XYZ 数组，调用期间有效。</param>
        /// <param name="length">数组元素总数，为三的倍数且至少300。</param>
        /// <param name="voxel">正且有限的粗体素边长，毫米。</param>
        /// <param name="modelSamples">PPF 模板点数上限，50 至 3000。</param>
        /// <param name="method">原生算法编号 1 至 3，随句柄保存到释放为止。</param>
        /// <param name="error">独占的1024字节错误缓冲区，失败时写入 UTF-8。</param>
        /// <returns>由托管端释放的模型，失败时为无效句柄。</returns>
        [DllImport(Library, EntryPoint="createModelForMethod", ExactSpelling=true, CallingConvention=CallingConvention.Cdecl)]
        private static extern SurfaceModel Create([In] float[] xyz, int length, float voxel, int modelSamples, CoarseMethod method, [Out] byte[] error);

        /// <summary>锁定句柄生命周期并同步执行选定的粗定位和两阶段精配准。</summary>
        /// <param name="model">尚未释放的有效模板。</param>
        /// <param name="xyz">只读场景 XYZ 数组，单位毫米。</param>
        /// <param name="length">数组元素总数，至少300且为三的倍数。</param>
        /// <param name="minScore">覆盖率下限，零到一。</param>
        /// <param name="distance">正且有限的对应距离，毫米。</param>
        /// <param name="sceneSamples">当前帧 PPF 场景点数上限，100 至 10000。</param>
        /// <param name="output">独占输出数组，至少包含 capacity 乘19个元素。</param>
        /// <param name="capacity">可写入的目标数量，至少一。</param>
        /// <param name="error">独占的1024字节 UTF-8 错误缓冲区。</param>
        /// <returns>返回写入数量，零为无命中，负数为错误。</returns>
        [DllImport(Library, EntryPoint="findModelWithSamples", ExactSpelling=true, CallingConvention=CallingConvention.Cdecl)]
        private static extern int Find(SurfaceModel model, [In] float[] xyz, int length, double minScore,
            double distance, int sceneSamples, [Out] double[] output, int capacity, [Out] byte[] error);

        /// <summary>归还原生模板引用，仅允许 SafeHandle 在调用结束后执行一次。</summary>
        /// <param name="model">建模返回的尚未释放的原生地址。</param>
        [DllImport(Library, EntryPoint="releaseModel", ExactSpelling=true, CallingConvention=CallingConvention.Cdecl)]
        private static extern void Release(IntPtr model);

        /// <summary>在关闭或终结时释放原生索引，正在执行的封送调用结束后才会进入此方法。</summary>
        /// <returns>原生释放函数正常返回即为成功。</returns>
        protected override bool ReleaseHandle()
        {
            Release(handle);
            return true;
        }

        /// <summary>按默认上限 450 对模板执行粗细采样并建立 PPF 特征索引。返回后可复用或释放输入数组。</summary>
        /// <param name="xyz">非空连续 XYZ 毫米坐标，全部有限，粗细采样后至少分别有20和100点。</param>
        /// <param name="voxel">粗体素边长，正有限毫米值，默认6，精体素不超过2。</param>
        /// <returns>可重复查找的模型，调用方应通过 using 释放。</returns>
        /// <exception cref="ArgumentNullException">模板数组为空引用。</exception>
        /// <exception cref="InvalidOperationException">坐标、体素或几何特征无效，或原生建模失败。</exception>
        public static SurfaceModel createModel(float[] xyz, float voxel = 6)
        {
            return createModel(xyz, voxel, 450);
        }

        /// <summary>对模板执行粗细采样并建立 PPF 特征索引。返回后可复用或释放输入数组。</summary>
        /// <param name="xyz">非空连续 XYZ 毫米坐标，全部有限，粗细采样后至少分别有20和100点。</param>
        /// <param name="voxel">粗体素边长，正有限毫米值，精体素不超过2。</param>
        /// <param name="modelSamples">PPF 模板采样点数上限，整数 50 至 3000，修改后须重建模型。</param>
        /// <returns>可重复查找的模型，调用方应通过 using 释放。</returns>
        /// <exception cref="ArgumentNullException">模板数组为空引用。</exception>
        /// <exception cref="InvalidOperationException">采样上限、坐标、体素或几何特征无效，或原生建模失败。</exception>
        public static SurfaceModel createModel(float[] xyz, float voxel, int modelSamples)
        {
            return createModel(xyz, voxel, modelSamples, CoarseMethod.Ppf);
        }

        /// <summary>同步复制模板并准备粗细采样和协方差，仅 PPF 额外建立点对索引。后续查找沿用所选算法。</summary>
        /// <param name="xyz">非空有限 XYZ 毫米数组，调用期间不可修改，粗细采样后至少分别有 20 和 100 点。</param>
        /// <param name="voxel">正有限粗体素边长，毫米，精体素不超过 2 毫米。</param>
        /// <param name="modelSamples">50 至 3000 的整数，仅 PPF 使用此上限，其他算法可传 450。</param>
        /// <param name="method">单个有效粗定位方法，切换时应释放旧模型并重新创建。</param>
        /// <returns>调用方独占的安全句柄，可跨帧复用，使用完毕通过 using 或 Dispose 释放。</returns>
        /// <exception cref="ArgumentNullException">模板数组为空引用。</exception>
        /// <exception cref="InvalidOperationException">方法、采样参数或模板无效，或原生建模失败。</exception>
        public static SurfaceModel createModel(float[] xyz, float voxel, int modelSamples, CoarseMethod method)
        {
            if (xyz == null) throw new ArgumentNullException("xyz");
            var error = new byte[1024];
            var model = Create(xyz, xyz.Length, voxel, modelSamples, method, error);
            if (!model.IsInvalid) return model;
            model.Dispose();
            throw new InvalidOperationException(Encoding.UTF8.GetString(error).TrimEnd('\0'));
        }

        /// <summary>按默认场景采样上限 2000 同步匹配一帧场景，沿用建模体素，按覆盖率降序返回去重结果。耗时计算建议放在工作线程。</summary>
        /// <param name="xyz">非空连续 XYZ 毫米坐标，全部有限，粗细采样后至少分别有20和100点。</param>
        /// <param name="minScore">最低覆盖率，取零到一，默认0.6。</param>
        /// <param name="distance">配准及评分的最大对应距离，正有限毫米值，默认35。</param>
        /// <returns>最多四个独立结果，无合格目标时为空数组。</returns>
        /// <exception cref="ArgumentNullException">场景数组为空引用。</exception>
        /// <exception cref="ObjectDisposedException">模型已关闭。</exception>
        /// <exception cref="InvalidOperationException">输入无效、特征不足或原生配准失败。</exception>
        public Match[] findModel(float[] xyz, double minScore = 0.6, double distance = 35)
        {
            return findModel(xyz, minScore, distance, 2000);
        }

        /// <summary>同步匹配一帧场景，沿用建模体素，按覆盖率降序返回去重结果。耗时计算建议放在工作线程。</summary>
        /// <param name="xyz">非空连续 XYZ 毫米坐标，全部有限，粗细采样后至少分别有20和100点。</param>
        /// <param name="minScore">最低覆盖率，取零到一。</param>
        /// <param name="distance">配准及评分的最大对应距离，正有限毫米值。</param>
        /// <param name="sceneSamples">PPF 场景采样点数上限，整数 100 至 10000，仅影响当前帧投票。</param>
        /// <returns>最多四个独立结果，无合格目标时为空数组。</returns>
        /// <exception cref="ArgumentNullException">场景数组为空引用。</exception>
        /// <exception cref="ObjectDisposedException">模型已关闭。</exception>
        /// <exception cref="InvalidOperationException">输入无效、特征不足或原生配准失败。</exception>
        public Match[] findModel(float[] xyz, double minScore, double distance, int sceneSamples)
        {
            return findModel(xyz, minScore, distance, sceneSamples, Capacity);
        }

        /// <summary>同步匹配一帧场景，沿用建模体素，按覆盖率降序返回去重结果。耗时计算建议放在工作线程。</summary>
        /// <param name="xyz">非空连续 XYZ 毫米坐标，全部有限，粗细采样后至少分别有20和100点。</param>
        /// <param name="minScore">最低覆盖率，取零到一。</param>
        /// <param name="distance">配准及评分的最大对应距离，正有限毫米值。</param>
        /// <param name="sceneSamples">PPF 场景采样点数上限，整数 100 至 10000，仅影响当前帧投票。</param>
        /// <param name="numMatches">本帧最多返回的产品数，整数 1 至 10，影响分区域精配准预算。</param>
        /// <exception cref="ArgumentOutOfRangeException">产品数量超出范围。</exception>
        /// <remarks>同步调用期间不得修改输入数组或释放模型。输出由调用方持有。</remarks>
        /// <returns>最多指定数量的独立结果，无合格目标时为空数组。</returns>
        /// <exception cref="ArgumentNullException">场景数组为空引用。</exception>
        /// <exception cref="ObjectDisposedException">模型已关闭。</exception>
        /// <exception cref="InvalidOperationException">输入无效、特征不足或原生配准失败。</exception>
        public Match[] findModel(float[] xyz, double minScore, double distance, int sceneSamples, int numMatches)
        {
            if (numMatches < 1 || numMatches > 10) throw new ArgumentOutOfRangeException("numMatches", "查找数量须为 1 至 10");
            if (xyz == null) throw new ArgumentNullException("xyz");
            var error = new byte[1024];
            var data = new double[numMatches * Stride];
            int count = Find(this, xyz, xyz.Length, minScore, distance, sceneSamples, data, numMatches, error);
            if (count < 0) throw new InvalidOperationException(Encoding.UTF8.GetString(error).TrimEnd('\0'));
            var results = new Match[count];
            for (int i = 0; i < count; ++i) results[i] = new Match(data, i * Stride);
            return results;
        }
    }
}
