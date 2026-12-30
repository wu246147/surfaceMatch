using System;
using System.IO;
using System.Diagnostics;
using System.Collections.Generic;
using SurfaceMatching;
using WpfDemo;
/// <summary>单进程依次测量三种定位方法，输出二进制记录供跨版本逐字节比较。只在测试目录运行，输出文件随指定前缀覆盖。</summary>
internal static class ParallelMatchCheck {
    /// <summary>默认生成三个相同工件，指定点云路径则按现场深度范围读入。预热后连续三次匹配，逐次保存有序结果，退出时释放模板。</summary>
    /// <param name="args">首项为输出前缀，另可提供模板和场景 PLY 路径各一个。读写或匹配失败直接终止。</param>
    static void Main(string[] args) {
        if(args.Length!=1 && args.Length!=3) throw new ArgumentException("请提供输出前缀，或另附模板和场景路径");
        // 非对称缺口、孔和台阶同时提供轮廓与深度约束，三个目标沿 X 轴相隔 240 毫米。
        var a=new List<float>(); var b=new List<float>();
        for(int x=-45;x<=45;x++) for(int y=-30;y<=30;y++){
            if((x-15)*(x-15)+y*y<100 || (x<-25 && y>10)) continue;
            float z=x>25 && y<0?15:0;
            a.AddRange(new float[]{x*2,y*2,z});
            for(int i=0;i<3;i++) b.AddRange(new float[]{x*2+240*i,y*2,600+z});
        }
        float[] m=a.ToArray(),s=b.ToArray();
        if(args.Length==3){
            m=new CloudIO{Path=args[1]}.Load(false);
            s=new CloudIO{Path=args[2],Min=600,Max=700}.Load(true);
        }
        Console.WriteLine("{0} {1} {2}",args[0],m.Length/3,s.Length/3);
        for(int k=1;k<=3;k++)
        using(var model=SurfaceModel.createModel(m,6,180,(CoarseMethod)k)){
            for(int i=0;i<4;i++){
                var t=Stopwatch.StartNew();
                var r=model.findModel(s,0.6,15,1000,4);
                t.Stop();
                if(args.Length==1 && r.Length!=3) throw new InvalidOperationException("合成场景应检出三个目标");
                Console.WriteLine("{0} {1} {2} {3:F2} ms",k,i,r.Length,t.Elapsed.TotalMilliseconds);
                using(var w=new BinaryWriter(File.Create(args[0]+k+"-"+i+".bin"))){
                    foreach(var h in r){
                        foreach(double d in h.Pose) w.Write(d);
                        w.Write(h.Score); w.Write(h.Inliers); w.Write(h.Rmse);
                    }
                }
            }
        }
    }
}
