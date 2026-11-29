# 桌面与安卓内容修订验收

两端程序版本均为 1.0.1，讲义使用内容修订 `2026-11-29-f191a9924a`。本次更新覆盖 8 章 60 节。

## Windows 阅读器

- 正式版从首页逐节进入 60 节，每页均核对新讲解和展开前的变式题面，正常退出。
- 另在未关联主教材、断网的同源阅读器中逐节检查公式、插图、提示、解答与页内目录。各页共显示 13,992 个公式图实例、93 个插图实例，展开 239 个折叠区，未捕获页面异常或外网请求。
- §1.1 的三级筛选图可以用来区分末端出口数相对于两种入射束的比例。§6.2 的式（6.36）保留完整传播核和源项，双源散射算例逐行给出从复振幅到强度的运算。
- 完整 ZIP 通过 CRC 与解压后逐文件校验。正式程序验证了发行签名、277 个发行清单文件与 25,071 项资源指纹。在验收副本上分别改动说明文件和签名后，程序对两种情况均拒绝通过校验。

## 安卓阅读器

60 节正文与 Windows 同次内容包一致。Android 15 模拟器在飞行模式、未关联教材 PDF 时，从首页进入 §1.1 及 §6.2 并展开自测。两节重点公式和算例已按手机宽度复核。实体手机尚未实测。[安卓测试范围与设备要求](ANDROID.md)

## 下载校验

| 平台 | 文件名 | 字节数 |
|---|---|---:|
| Windows x64 | `Advanced-Quantum-Mechanics-Reader-v1.0.1-win-x64.zip` | 493,431,791 |
| Android | `Advanced-Quantum-Mechanics-Reader-v1.0.1-Android.apk` | 169,247,272 |

两份下载包的 SHA-256 见 [SHA256SUMS.txt](../SHA256SUMS.txt)。旧版记录可查 [Windows v1.0.1 首发验收](https://github.com/HWMiiii/advanced-quantum-mechanics-notes/blob/app-v1.0.1/docs/VALIDATION.md) 和 [安卓 v1.0.1 首发说明](https://github.com/HWMiiii/advanced-quantum-mechanics-notes/releases/tag/android-v1.0.1)。
