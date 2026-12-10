# SolarWM 服务器环境变量（腾讯云 Cloud Studio，L40）。
# 用法：每次打开新终端后执行  source /workspace/solarwm-env.sh
#
# 本文件是按服务器上实际使用的目录重新整理的，不是服务器上原始文件的逐字副本。
# 如服务器上的目录有变化，修改下面各变量的取值即可。
# 不要在本文件里写 Hugging Face token、密码等敏感信息。

# Python 虚拟环境（由 uv 管理，没有 pip）。解释器为 $V/python，例如：
#   $V/python tools/check_testset.py ...
#   $V/torchrun --standalone --nproc-per-node=1 -m solar infer ...
export V=/workspace/solarwm-venv

# 仓库根目录
export SOLAR_REPO=/workspace

# 模型根目录，包含 SolarWM-5B-base 和 SolarWM-5B-sgf-stage2-81f 两个目录
export SOLAR_MODEL_ROOT=/workspace/solarwm-models

# 测试集根目录，包含 indexes/、probe/、wds/
export SOLAR_TEST_ROOT=/workspace/solarwm-data/SolarWM-Data_test-set-v1

# 推理输出根目录
export SOLAR_OUTPUT_ROOT=/workspace/solarwm-outputs
