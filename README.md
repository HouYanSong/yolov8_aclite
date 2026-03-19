# 昇腾310 C++部署YOLOv8-ByteTrack
![](result.gif)

## ACLLite 快速部署
**安装步骤**
- 设置环境变量，配置程序编译依赖的头文件，库文件路径
```shell
export DDK_PATH=/usr/local/Ascend/cann-8.5.0
export NPU_HOST_LIB=/usr/local/Ascend/cann-8.5.0/x86_64-linux/lib64
export THIRDPART_PATH=${DDK_PATH}/thirdpart
export LD_LIBRARY_PATH=${THIRDPART_PATH}/lib:$NPU_HOST_LIB:$LD_LIBRARY_PATH
```
- 创建`THIRDPART_PATH`路径
```shell
mkdir -p ${THIRDPART_PATH}
```
- 执行以下命令安装`x264`
```shell
# 下载x264
git clone https://code.videolan.org/videolan/x264.git
cd x264
# 安装x264
./configure --enable-shared --disable-asm
make
sudo make install
sudo cp /usr/local/lib/libx264.so.165 /lib
```   
- 安装`FFmpeg`开发包（包含头文件和静态库）
```shell
apt install -y ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libavdevice-dev libavfilter-dev libswresample-dev
```  
- 执行以下命令安装`acllite`
```shell
cd acllite
make clean
sudo -E make install
mkdir -p /usr/local/Ascend/cann-8.5.0/thirdpart/include/acllite
mkdir -p /usr/local/Ascend/cann-8.5.0/thirdpart/lib
cp -R ./include/* /usr/local/Ascend/cann-8.5.0/thirdpart/include/acllite/
cp -R ./out/x86_64/lib*.so /usr/local/Ascend/cann-8.5.0/thirdpart/lib/
```   

## ATC 模型转换
```shell
atc --model=best_m.onnx --framework=5 --output=best_m --input_format=NCHW --input_shape="images:1,3,800,800" --precision_mode_v2=fp16 --log=info --soc_version=Ascend310P1 
```
```shell
ATC start working now, please wait for a moment.
.Warning: tiling offset out of range, index: 32
...
ATC run success, welcome to the next use.
```

## YOLOv8 检测跟踪
```shell
sudo apt install libeigen3-dev
rm -fr build
cmake -S . -B build
cmake --build build
./build/main
```
```shell
The environment has been set
(base) root@orangepi:~# cd /root/workspace/yolov8_acldllib
(base) root@orangepi:~/workspace/yolov8_acldllib# rm -fr build
(base) root@orangepi:~/workspace/yolov8_acldllib# cmake -S . -B build
-- The C compiler identification is GNU 11.4.0
-- The CXX compiler identification is GNU 11.4.0
-- Detecting C compiler ABI info
-- Detecting C compiler ABI info - done
-- Check for working C compiler: /usr/bin/cc - skipped
-- Detecting C compile features
-- Detecting C compile features - done
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Found OpenCV: /usr (found version "4.5.4") 
-- Configuring done
-- Generating done
-- Build files have been written to: /root/workspace/yolov8_acldllib/build
(base) root@orangepi:~/workspace/yolov8_acldllib# cmake --build build
[ 10%] Building CXX object CMakeFiles/yolov8Infer.dir/src/yolov8Infer.cpp.o
[ 20%] Linking CXX static library libyolov8Infer.a
[ 20%] Built target yolov8Infer
[ 30%] Building CXX object CMakeFiles/bytetrack.dir/bytetrack/src/BYTETracker.cpp.o
[ 40%] Building CXX object CMakeFiles/bytetrack.dir/bytetrack/src/STrack.cpp.o
[ 50%] Building CXX object CMakeFiles/bytetrack.dir/bytetrack/src/kalmanFilter.cpp.o
[ 60%] Building CXX object CMakeFiles/bytetrack.dir/bytetrack/src/lapjv.cpp.o
[ 70%] Building CXX object CMakeFiles/bytetrack.dir/bytetrack/src/utils.cpp.o
[ 80%] Linking CXX static library libbytetrack.a
[ 80%] Built target bytetrack
[ 90%] Building CXX object CMakeFiles/main.dir/src/main.cpp.o
[100%] Linking CXX executable main
[100%] Built target main
(base) root@orangepi:~/workspace/yolov8_acldllib# ./build/main 
[INFO]  Acl init ok
[INFO]  Open device 0 ok
[INFO]  Use default context currently
[INFO]  Load model best_m.om success
[INFO]  Create model description success
[INFO]  Create model(best_m.om) output success
[INFO]  Init model best_m.om success
[INFO]  Init ByteTrack Success
[INFO]  Video Hidth: 1280,  Video Height: 720
[INFO]  Time:1025.211060ms, FPS:31.213083, Frame Count:32
[INFO]  Time:1012.981995ms, FPS:31.589899, Frame Count:32
[INFO]  Time:1026.619019ms, FPS:32.144348, Frame Count:33
[INFO]  Time:1003.520996ms, FPS:31.887724, Frame Count:32
[INFO]  Time:1002.228027ms, FPS:33.924416, Frame Count:34
[INFO]  Unload model best_m.om success
[INFO]  destroy context ok
[INFO]  Reset device 0 ok
[INFO]  Finalize acl ok
```