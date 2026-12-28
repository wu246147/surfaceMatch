from pathlib import Path
import re
import numpy as np
from PIL import Image

root = Path(r"E:\data\S\S_3d\fala")
params = dict(re.findall(rb"(fx|fy|cx|cy|ratio_z|offset_z)\s*=\s*([\d.]+)", (root/"相机内参.txt").read_bytes()))
fx,fy,cx,cy,scale = [float(params[k]) for k in (b"fx",b"fy",b"cx",b"cy",b"ratio_z")]
assert float(params[b"offset_z"]) == 0.0 and scale == 0.025
for batch,expected in [("0722",18)]:
    folder = root/"image"/batch
    files = sorted(folder.glob("20260722_*/Depth_[12].tiff"))
    assert len(files)==expected
    total = size = 0
    for src in files:
        with Image.open(src) as image:
            a = np.asarray(image)
        assert a.dtype==np.uint16 and a.shape==(1944,3200)
        # 只剔除零深度，按原像素顺序反投影到相机坐标系，单位为毫米。
        v,u = np.nonzero(a)
        n = len(u)
        assert n>0
        z = a[v,u]*scale
        xyz = np.empty((n,3),dtype="<f4")
        xyz[:,0] = (u-cx)*z/fx
        xyz[:,1] = (v-cy)*z/fy
        xyz[:,2] = z
        dst = src.with_name(src.stem.replace("Depth_", "3D_") + ".ply")
        tmp = dst.with_suffix(".ply.part")
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\nend_header\n".encode()
        with tmp.open("xb") as f:
            f.write(header)
            xyz.tofile(f)
        # 回读全部顶点，验证投影像素和深度原值均可恢复，再提交文件。
        assert tmp.stat().st_size==len(header)+12*n
        with tmp.open("rb") as f:
            assert f.read(len(header))==header
            x,y,d = np.fromfile(f,dtype="<f4").reshape(-1,3).T
        assert np.array_equal(np.rint(d/scale),a[v,u])
        assert np.array_equal(np.rint(x*fx/d+cx),u)
        assert np.array_equal(np.rint(y*fy/d+cy),v)
        tmp.rename(dst)
        total += n
        size += dst.stat().st_size
        print(batch,src.parent.name,dst.name,n,z.min(),z.max(),flush=True)
    print("TOTAL",batch,total,size,flush=True)

