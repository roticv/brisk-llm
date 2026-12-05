ggml_metal_has_tensor: tensor API disabled for pre-M5 and pre-A19 devices
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 2.045 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 3.934 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 1.445 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 6.053 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.971 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 5.886 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 10.978 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 2.144 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 5.648 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 9.470 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.965 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 5.603 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 1.466 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.277 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'norm' library in 3.912 sec
ggml_metal_library_compile_all: compiled 'unary' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.082 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 5.603 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 2.059 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'rope' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'conv' library in 3.878 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 3.799 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 1.501 sec
ggml_metal_library_compile_all: compiled 'pool' library in 9.194 sec
ggml_metal_library_compile_all: compiled 'misc' library in 1.040 sec
ggml_metal_library_compile_all: loaded 37 libraries from embedded data in 10.978 sec (max single = 10.978 sec)
ggml_metal_rsets_init: creating a residency set collection (keep_alive = 180 s)
ggml_metal_device_init: GPU name:   MTL0 (Apple M4)
ggml_metal_device_init: GPU family: MTLGPUFamilyApple9  (1009)
ggml_metal_device_init: GPU family: MTLGPUFamilyMetal4  (5002)
ggml_metal_device_init: simdgroup reduction   = true
ggml_metal_device_init: simdgroup matrix mul. = true
ggml_metal_device_init: has unified memory    = true
ggml_metal_device_init: has bfloat            = true
ggml_metal_device_init: has tensor            = false
ggml_metal_device_init: use residency sets    = true
ggml_metal_device_init: use shared buffers    = true
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 26800.60 MB
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           pp512 |         71.50 ± 3.70 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           tg128 |         11.49 ± 0.26 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |      10 |           pp512 |         86.28 ± 1.66 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |      10 |           tg128 |          8.72 ± 1.88 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           pp512 |        315.46 ± 1.31 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |       4 |           tg128 |         24.32 ± 0.02 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |      10 |           pp512 |        306.53 ± 5.82 |
| qwen4exp 35B.A3B Q4_K - Medium |  30.63 GiB |    55.52 B | MTL,BLAS   |      10 |           tg128 |         23.65 ± 0.24 |

build: 230c2d5d (1598)
