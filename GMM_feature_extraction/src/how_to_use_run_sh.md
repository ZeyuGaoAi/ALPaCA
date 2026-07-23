## 方式A：按目录自动发现原型文件

```bash
chmod +x run_wsi_single.sh

./run_wsi_single.sh \
  MUSK more_version \
  /data/mycase/ONE_WSI_DIR \
  /data/mycase_out \
  /path/to/protos_dir \
  # 可选环境变量覆盖：
  # TAU=1.0 BATCH_SIZE=4096 SCALE_ORDER=0_1024,1_512,1_1024 FLATTEN=1
```

## 方式B：显式逐尺度指定原型 pkl

```bash
TAU=1.0 FLATTEN=1 \
PROTO_1024=/abs/path/prototypes_c32_kmeans_num_1.0e+05_1024_conch.pkl \
PROTO_2048=/abs/path/prototypes_c16_kmeans_num_1.0e+05_2048_conch.pkl \
PROTO_4096=/abs/path/prototypes_c8_kmeans_num_1.0e+05_4096_conch.pkl \
./run_wsi_single.sh conch less_version /data/ONE_WSI_DIR /data/out
```

## 方式C：用单一原型 pkl 兜底（不分尺度）

```bash
python wsi_single_demo.py \
  --encoder uni_v1 \
  --version more_version \
  --prototype_path /path/to/prototypes_c64_..._1024_uni_v1.pkl \
  --data_path /data/ONE_WSI_DIR \
  --out_path /data/out \
  --tau 1.0 --scale_order 0_1024,1_512,1_1024 --flatten
```

---
