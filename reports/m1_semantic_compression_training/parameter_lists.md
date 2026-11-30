# 参数清单（单batch审计）

可训练：10552个参数；冻结：37219个参数。仅说明当前实例化状态，不表示训练已获准启动。

| 参数 | 形状 | 元素数 | 状态 |
| --- | --- | ---: | --- |
| semantic_provider.heads.optical.layers.0.weight | [8, 64, 3, 3] | 4608 | trainable |
| semantic_provider.heads.optical.layers.0.bias | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.1.weight | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.1.bias | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.3.weight | [8, 8, 3, 3] | 576 | trainable |
| semantic_provider.heads.optical.layers.3.bias | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.4.weight | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.4.bias | [8] | 8 | trainable |
| semantic_provider.heads.optical.layers.6.weight | [4, 8, 1, 1] | 32 | trainable |
| semantic_provider.heads.optical.layers.6.bias | [4] | 4 | trainable |
| semantic_provider.heads.sar.layers.0.weight | [8, 64, 3, 3] | 4608 | trainable |
| semantic_provider.heads.sar.layers.0.bias | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.1.weight | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.1.bias | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.3.weight | [8, 8, 3, 3] | 576 | trainable |
| semantic_provider.heads.sar.layers.3.bias | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.4.weight | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.4.bias | [8] | 8 | trainable |
| semantic_provider.heads.sar.layers.6.weight | [4, 8, 1, 1] | 32 | trainable |
| semantic_provider.heads.sar.layers.6.bias | [4] | 4 | trainable |
| semantic_provider.prototype_bank.prototypes | [4, 4] | 16 | trainable |
| matcher.log_temperature | [] | 1 | frozen |
| matcher.no_match | [] | 1 | frozen |
| matcher.backbone.adapters.0.0.weight | [16, 3, 3, 3] | 432 | frozen |
| matcher.backbone.adapters.0.1.weight | [16] | 16 | frozen |
| matcher.backbone.adapters.0.1.bias | [16] | 16 | frozen |
| matcher.backbone.adapters.1.0.weight | [16, 1, 3, 3] | 144 | frozen |
| matcher.backbone.adapters.1.1.weight | [16] | 16 | frozen |
| matcher.backbone.adapters.1.1.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.dw.conv.weight | [16, 1, 3, 3] | 144 | frozen |
| matcher.backbone.stages.0.0.dw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.dw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.dw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.dw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.pw.conv.weight | [16, 16, 1, 1] | 256 | frozen |
| matcher.backbone.stages.0.0.pw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.pw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.pw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.0.pw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.dw.conv.weight | [16, 1, 3, 3] | 144 | frozen |
| matcher.backbone.stages.0.1.dw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.dw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.dw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.dw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.pw.conv.weight | [16, 16, 1, 1] | 256 | frozen |
| matcher.backbone.stages.0.1.pw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.pw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.pw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.stages.0.1.pw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.stages.1.0.dw.conv.weight | [32, 1, 3, 3] | 288 | frozen |
| matcher.backbone.stages.1.0.dw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.dw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.dw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.dw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.pw.conv.weight | [32, 32, 1, 1] | 1024 | frozen |
| matcher.backbone.stages.1.0.pw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.pw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.pw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.0.pw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.dw.conv.weight | [32, 1, 3, 3] | 288 | frozen |
| matcher.backbone.stages.1.1.dw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.dw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.dw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.dw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.pw.conv.weight | [32, 32, 1, 1] | 1024 | frozen |
| matcher.backbone.stages.1.1.pw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.pw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.pw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.stages.1.1.pw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.stages.2.0.dw.conv.weight | [64, 1, 3, 3] | 576 | frozen |
| matcher.backbone.stages.2.0.dw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.dw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.dw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.dw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.pw.conv.weight | [64, 64, 1, 1] | 4096 | frozen |
| matcher.backbone.stages.2.0.pw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.pw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.pw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.0.pw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.dw.conv.weight | [64, 1, 3, 3] | 576 | frozen |
| matcher.backbone.stages.2.1.dw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.dw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.dw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.dw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.pw.conv.weight | [64, 64, 1, 1] | 4096 | frozen |
| matcher.backbone.stages.2.1.pw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.pw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.pw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.1.pw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.dw.conv.weight | [64, 1, 3, 3] | 576 | frozen |
| matcher.backbone.stages.2.2.dw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.dw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.dw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.dw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.pw.conv.weight | [64, 64, 1, 1] | 4096 | frozen |
| matcher.backbone.stages.2.2.pw.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.pw.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.pw.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.stages.2.2.pw.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.down.0.0.conv.weight | [16, 1, 3, 3] | 144 | frozen |
| matcher.backbone.down.0.0.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.down.0.0.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.down.0.0.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.down.0.0.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.down.0.1.conv.weight | [32, 16, 1, 1] | 512 | frozen |
| matcher.backbone.down.0.1.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.down.0.1.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.down.0.1.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.down.0.1.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.down.1.0.conv.weight | [32, 1, 3, 3] | 288 | frozen |
| matcher.backbone.down.1.0.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.down.1.0.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.down.1.0.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.down.1.0.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.down.1.1.conv.weight | [64, 32, 1, 1] | 2048 | frozen |
| matcher.backbone.down.1.1.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.down.1.1.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.down.1.1.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.down.1.1.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.lateral.0.conv.weight | [16, 16, 1, 1] | 256 | frozen |
| matcher.backbone.lateral.0.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.lateral.0.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.lateral.0.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.lateral.0.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.lateral.1.conv.weight | [32, 32, 1, 1] | 1024 | frozen |
| matcher.backbone.lateral.1.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.lateral.1.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.lateral.1.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.lateral.1.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.lateral.2.conv.weight | [64, 64, 1, 1] | 4096 | frozen |
| matcher.backbone.lateral.2.bn.norms.0.weight | [64] | 64 | frozen |
| matcher.backbone.lateral.2.bn.norms.0.bias | [64] | 64 | frozen |
| matcher.backbone.lateral.2.bn.norms.1.weight | [64] | 64 | frozen |
| matcher.backbone.lateral.2.bn.norms.1.bias | [64] | 64 | frozen |
| matcher.backbone.up.0.conv.weight | [16, 32, 1, 1] | 512 | frozen |
| matcher.backbone.up.0.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.up.0.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.up.0.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.up.0.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.up.1.conv.weight | [32, 64, 1, 1] | 2048 | frozen |
| matcher.backbone.up.1.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.up.1.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.up.1.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.up.1.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.fuse.0.dw.conv.weight | [16, 1, 3, 3] | 144 | frozen |
| matcher.backbone.fuse.0.dw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.fuse.0.dw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.fuse.0.dw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.fuse.0.dw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.fuse.0.pw.conv.weight | [16, 16, 1, 1] | 256 | frozen |
| matcher.backbone.fuse.0.pw.bn.norms.0.weight | [16] | 16 | frozen |
| matcher.backbone.fuse.0.pw.bn.norms.0.bias | [16] | 16 | frozen |
| matcher.backbone.fuse.0.pw.bn.norms.1.weight | [16] | 16 | frozen |
| matcher.backbone.fuse.0.pw.bn.norms.1.bias | [16] | 16 | frozen |
| matcher.backbone.fuse.1.dw.conv.weight | [32, 1, 3, 3] | 288 | frozen |
| matcher.backbone.fuse.1.dw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.fuse.1.dw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.fuse.1.dw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.fuse.1.dw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.fuse.1.pw.conv.weight | [32, 32, 1, 1] | 1024 | frozen |
| matcher.backbone.fuse.1.pw.bn.norms.0.weight | [32] | 32 | frozen |
| matcher.backbone.fuse.1.pw.bn.norms.0.bias | [32] | 32 | frozen |
| matcher.backbone.fuse.1.pw.bn.norms.1.weight | [32] | 32 | frozen |
| matcher.backbone.fuse.1.pw.bn.norms.1.bias | [32] | 32 | frozen |
| matcher.backbone.descriptor.weight | [32, 64, 1, 1] | 2048 | frozen |
| matcher.backbone.descriptor.bias | [32] | 32 | frozen |
| matcher.local.log_temperature | [] | 1 | frozen |
| matcher.local.project.weight | [32, 16] | 512 | frozen |
