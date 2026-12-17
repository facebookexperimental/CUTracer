ARCH ?= all
NVCCFLAGS := -arch=$(ARCH) -O3 -g -lineinfo -Wno-deprecated-gpu-targets

all: vectoradd.cu
	nvcc $(NVCCFLAGS) vectoradd.cu -o vectoradd

clean:
	rm -f vectoradd
