CC      = gcc
CFLAGS  = -O3 -march=native -ffast-math -funroll-loops -fopenmp -fPIC -shared
LDFLAGS = -lm -fopenmp
TARGET  = libaura_cpu.so
SRC     = aura_cpu_kernel.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
