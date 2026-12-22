set -euo pipefail
cd /root/tmc190/conv360/scripts
g++ -Wall -Wextra -std=c++17 -fPIC -shared -O2 -fno-fast-math -frounding-math -ffp-contract=off iv.cpp -o ../aux/libinterval.so.stage
python -c 'import ctypes; x=ctypes.CDLL("../aux/libinterval.so.stage"); assert x.itest()==1;print("FPU_TEST_OK")'
test ! -e ../aux/libinterval.so
mv ../aux/libinterval.so.stage ../aux/libinterval.so
sha256sum iv.cpp ../aux/libinterval.so