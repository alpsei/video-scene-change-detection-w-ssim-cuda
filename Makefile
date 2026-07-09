NVCC = nvcc
CXX = g++
CXXFLAGS = -std=c++17 -fopenmp `pkg-config --cflags opencv4`
LIBS = `pkg-config --libs opencv4` -L/usr/local/cuda/lib64 -lcudart -lgomp -lstdc++

TARGET = main
OBJS = src/cuda_kernels.o src/disk_writer.o src/scene_detector.o main.o

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) -o $(TARGET) $(OBJS) $(LIBS)

src/cuda_kernels.o: src/cuda_kernels.cu
	$(NVCC) -c src/cuda_kernels.cu -o src/cuda_kernels.o -std=c++17

src/disk_writer.o: src/disk_writer.cpp
	$(CXX) -c src/disk_writer.cpp -o src/disk_writer.o $(CXXFLAGS)

src/scene_detector.o: src/scene_detector.cpp
	$(CXX) -c src/scene_detector.cpp -o src/scene_detector.o $(CXXFLAGS)

main.o: main.cu
	$(NVCC) -c main.cu -o main.o -std=c++17

clean:
	rm -f src/*.o *.o $(TARGET)