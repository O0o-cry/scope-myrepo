import os
import glob
import numpy as np
import SimpleITK as sitk
from skimage.transform import iradon


def gene_angle(num_angle: int = 720) -> np.ndarray:
    """等价于 MATLAB gene_angle.m"""
    return np.linspace(0.0, 180.0, num_angle, endpoint=False)


def main():
    sino_dir = r"output\sino"
    out_dir = r"output\img2"
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(sino_dir, "*.nii")))
    if not files:
        raise FileNotFoundError(f"未在 {sino_dir} 找到 .nii 文件")

    theta = gene_angle(720)

    for filepath in files:
        # SimpleITK 读入的 2D 数组与 MATLAB niftiread 互为转置
        sino_raw = sitk.GetArrayFromImage(sitk.ReadImage(filepath)).astype(np.float64)
        sin_img = sino_raw.T  # 对齐 MATLAB 中的 (探测器数, 720)

        print(f"处理文件: {os.path.basename(filepath)} | MATLAB对齐后形状: {sin_img.shape}")

        # 对齐 MATLAB: iradon(sin_img, gene_angle(720), 256)
        recon = iradon(
            sin_img,
            theta=theta,
            output_size=256,
            filter_name="ramp",      # 等价于 MATLAB 默认的 Ram-Lak
            interpolation="linear",  # 等价于 MATLAB 默认的 linear
            circle=False,            # 等价于 MATLAB 默认不裁剪四角
        ).astype(np.float32)

        # 转置回 SimpleITK 坐标系以对齐 MATLAB niftiwrite 的方向
        out_path = os.path.join(out_dir, "scope_recon.nii")
        sitk.WriteImage(sitk.GetImageFromArray(recon.T), out_path)
        print(f"已保存至: {out_path} | 形状: {recon.shape} | 范围: [{recon.min():.4f}, {recon.max():.4f}]")


if __name__ == "__main__":
    main()